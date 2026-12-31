"""
dr_aci.py
Online alerting layer: the proposed delay-robust, event-triggered miss-rate controller
(DR-ACI) and the baselines.

All methods run on the same event stream:
  t[i]   issuance time (hours, integer or float)
  r[i]   reveal time, r[i] > t[i]
  S[i,l] score of forecast i at level l (l = 0..L-1 stands for C, M, X), in [0, 1]
  c[i]   true class 0..L (0 = below C)
Convention (as in the theory): at an instant where reveals and issuances coincide,
all reveals are processed first. The alert rule is non-strict: alert at level l if
S[i,l] >= tau_l. Alert level A_i = max{l : S[i,l] >= tau_l} (0 if none), so an alert at a
higher level implies alerts at all lower levels.
"""
import numpy as np
try:
    import numba as nb
except ImportError:            # the reference implementation below needs numpy only
    nb = None


def log_odds(p, eps=1e-12):
    q = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(q / (1 - q))


def centered_scale(p, b, T=1.0):
    """Score scale: s = sigmoid((logit(p) - b) / T) with b the log odds of the calibrated threshold
    of the level, so every level starts at tau_1 = 1/2 and a step of kappa changes the odds at
    which alerts start by the same factor at every level. Any increasing map keeps the bounds;
    the scale decides how many alarms a step costs (Theorem 3). T = 1 is used; T is varied only
    in the sensitivity test."""
    z = (log_odds(p) - np.asarray(b, float)) / T
    return 1.0 / (1.0 + np.exp(-z))


def pool_weights(c, W, omega):
    """Pooled control of the top level (Theorem 4): forecasts of class exactly L-1 also update
    the threshold of level L, with omega times their own weight. W (n, L) >= 0 are the weights
    of the levels (0 for negatives). Lower levels are unchanged."""
    W = np.array(W, float).copy(); L = W.shape[1]
    k = np.asarray(c) == L - 1
    W[k, L - 1] = omega * W[k, L - 2]
    return W


def weighted_quantile_threshold(s, w, alpha):
    """Weighted split conformal start: largest calibration score v with
    sum w 1{s < v} <= alpha (sum w + max w); equals sc_threshold for unit weights up to ties."""
    k = (w > 0) & np.isfinite(s); s, w = s[k], w[k]
    if s.size == 0:
        return 0.0
    o = np.argsort(s, kind="stable"); cw = np.cumsum(w[o])
    j = np.searchsorted(cw, alpha * (cw[-1] + w.max()))
    return float(s[o][min(j, len(s) - 1)])


def block_excess(s, w, alpha, theta):
    """c(theta) of Theorem 3: max over blocks of consecutive revealed positives of
    sum w (1{s < theta} - alpha), at least 0. Inputs in reveal order."""
    x = np.concatenate([[0], np.cumsum(w * ((s < theta) - alpha))])
    return float((x - np.minimum.accumulate(x)).max())


def alert_levels(S_row, tau):
    """A = number of the highest level whose score clears its threshold (0 = none)."""
    hit = np.nonzero(S_row >= tau)[0]
    return int(hit.max() + 1) if hit.size else 0


def _schedule(t, r):
    """Merge issuance and reveal events into one ordered list of instants.
    Returns sorted unique instants and, for each, index arrays of reveals and issuances."""
    t = np.asarray(t, float)
    r = np.asarray(r, float)
    assert np.all(r > t), "reveal must be strictly after issuance"
    inst = np.unique(np.concatenate([t, r]))
    # group indices by instant
    ti = np.searchsorted(inst, t)
    ri = np.searchsorted(inst, r)
    iss = [[] for _ in range(len(inst))]
    rev = [[] for _ in range(len(inst))]
    for i in np.argsort(t, kind="stable"):
        iss[ti[i]].append(i)
    for i in np.argsort(r, kind="stable"):
        rev[ri[i]].append(i)
    return inst, rev, iss


class Controller:
    """Base class. Subclasses implement on_reveal(i, ...) and expose self.tau (array L)."""

    def __init__(self, L):
        self.L = L
        self.tau = np.zeros(L)

    def on_reveal(self, i, S, c, A):
        pass


class DRACI(Controller):
    """Proposed controller: per level l, update only on revealed level-l positives:
         tau_l <- tau_l - eta_l w_il (m - alpha_l),  m = 1{c >= l+1 and A < l+1}.
    w = None gives unit weights (per-forecast guarantee). With event weights
    w_il = 1 / (number of level-l positive forecasts attached to the same flare), every
    flare counts once and the guarantee holds for the event-averaged miss rate."""

    def __init__(self, tau1, eta, alpha, w=None, dormancy=None, cap=None):
        super().__init__(len(tau1))
        self.tau = np.array(tau1, float).copy()
        self.tau1 = self.tau.copy()
        self.eta = np.broadcast_to(np.asarray(eta, float), self.tau.shape).copy()
        self.alpha = np.broadcast_to(np.asarray(alpha, float), self.tau.shape).copy()
        self.w = w
        # dormancy reset (Corollary 2): if no level-l positive has been revealed for more than
        # `dormancy` hours, the next one first lifts tau_l back to at least tau1_l
        self.dormancy = dormancy
        self.last = np.full(self.L, np.nan)
        self.now = None
        self.resets = np.zeros(self.L, int)
        # threshold cap (Theorem 2): tau_l <- min(tau_l, cap). Scores lie in [0, 1], so any
        # tau above 1 already blocks every alert of that level; the cap only bounds how far
        # tau can drift upward, which gives the guarantee over every block of updates.
        self.cap = cap

    def on_reveal(self, i, S, c, A):
        for l in range(self.L):
            wi = (1.0 if c[i] >= l + 1 else 0.0) if self.w is None else self.w[i, l]
            if wi > 0:                              # level-l positive (or pooled, weight omega)
                if self.dormancy is not None and self.now is not None:
                    if np.isfinite(self.last[l]) and self.now - self.last[l] > self.dormancy and self.tau[l] < self.tau1[l]:
                        self.tau[l] = self.tau1[l]
                        self.resets[l] += 1
                    self.last[l] = self.now
                m = 1.0 if A[i] < l + 1 else 0.0    # miss at that level
                self.tau[l] -= self.eta[l] * wi * (m - self.alpha[l])
                if self.cap is not None and self.tau[l] > self.cap:
                    self.tau[l] = self.cap


class Static(Controller):
    """Fixed thresholds (Fixed-TSS or split conformal)."""

    def __init__(self, tau):
        super().__init__(len(tau))
        self.tau = np.array(tau, float).copy()


class MarginalACI(Controller):
    """Delayed ACI on the joint event {positive and missed}, updated on every revealed
    forecast with target alpha * pi_cal (pi_cal = calibration prevalence of level l)."""

    def __init__(self, tau1, eta, alpha, pi_cal):
        super().__init__(len(tau1))
        self.tau = np.array(tau1, float).copy()
        self.eta = np.broadcast_to(np.asarray(eta, float), self.tau.shape).copy()
        self.target = np.asarray(alpha, float) * np.asarray(pi_cal, float)

    def on_reveal(self, i, S, c, A):
        for l in range(self.L):
            m = 1.0 if (c[i] >= l + 1 and A[i] < l + 1) else 0.0
            self.tau[l] -= self.eta[l] * (m - self.target[l])


class RollingSC(Controller):
    """Split conformal recomputed on the most recent W revealed positives per level
    (initialised with the calibration positives). No guarantee under drift."""

    def __init__(self, cal_pos_scores, alpha, W):
        L = len(cal_pos_scores)
        super().__init__(L)
        self.alpha = np.broadcast_to(np.asarray(alpha, float), (L,)).copy()
        self.W = W
        self.buf = [list(np.asarray(v, float)[-W:]) for v in cal_pos_scores]
        self.tau = np.array([sc_threshold(np.array(b), a) for b, a in zip(self.buf, self.alpha)])

    def on_reveal(self, i, S, c, A):
        for l in range(self.L):
            if c[i] >= l + 1:
                self.buf[l].append(float(S[i, l]))
                if len(self.buf[l]) > self.W:
                    self.buf[l].pop(0)
                self.tau[l] = sc_threshold(np.array(self.buf[l]), self.alpha[l])


def sc_threshold(pos_scores, alpha):
    """Class-conditional split conformal threshold: tau = v_(k), k = floor(alpha (n+1)),
    v sorted ascending. A new exchangeable positive is missed (s < tau) w.p. <= alpha.
    If k = 0 every forecast must alert, tau = 0."""
    v = np.sort(np.asarray(pos_scores, float))
    k = int(np.floor(alpha * (len(v) + 1)))
    return float(v[k - 1]) if k >= 1 else 0.0


def run_stream(ctrl, t, r, S, c, record_tau=False):
    """Simulate a controller on the stream. Returns alert levels A (per forecast) and,
    optionally, the threshold path (instant, tau) after each instant."""
    S = np.asarray(S, float)
    c = np.asarray(c, int)
    A = np.full(len(c), -1, dtype=int)
    inst, rev, iss = _schedule(t, r)
    path_t, path_tau = [], []
    for k in range(len(inst)):
        ctrl.now = inst[k]
        for i in rev[k]:                  # reveals first
            assert A[i] >= 0
            ctrl.on_reveal(i, S, c, A)
        for i in iss[k]:                  # then decisions
            A[i] = alert_levels(S[i], ctrl.tau)
        if record_tau and iss[k]:
            path_t.append(inst[k])
            path_tau.append(ctrl.tau.copy())
    if record_tau:
        return A, np.array(path_t), np.array(path_tau)
    return A


def inflight_load(t, r, pos):
    """Q = max over rho of #{i : pos_i, t_i < rho <= r_i}.
    The count is constant between events, rises just after an issuance and falls just
    after a reveal, so every plateau ends at some reveal instant r_j (inclusive).
    Evaluating count(rho) = #{t_i < rho} - #{r_i < rho} at rho = r_j is therefore exact."""
    t = np.sort(np.asarray(t, float)[pos])
    r = np.sort(np.asarray(r, float)[pos])
    if t.size == 0:
        return 0
    cnt = np.searchsorted(t, r, side="left") - np.searchsorted(r, r, side="left")
    return int(cnt.max())


def inflight_load_w(t, r, w):
    """Weighted in-flight load Q_w = max over rho of sum{w_i : t_i < rho <= r_i} (w_i >= 0).
    Same plateau argument as inflight_load: evaluate at every reveal instant."""
    t = np.asarray(t, float); r = np.asarray(r, float); w = np.asarray(w, float)
    k = w > 0
    t, r, w = t[k], r[k], w[k]
    if t.size == 0:
        return 0.0
    ot, orr = np.argsort(t), np.argsort(r)
    ts_, wt = t[ot], np.concatenate([[0], np.cumsum(w[ot])])
    rs_, wr = r[orr], np.concatenate([[0], np.cumsum(w[orr])])
    q = wt[np.searchsorted(ts_, r, side="left")] - wr[np.searchsorted(rs_, r, side="left")]
    return float(q.max())


def miss_stats(A, c, level):
    """level is 1-based (1=C, 2=M, 3=X). Returns POD, FNR, FAR, TSS, alert rate."""
    pos = c >= level
    alert = A >= level
    tp = np.sum(pos & alert)
    fn = np.sum(pos & ~alert)
    fp = np.sum(~pos & alert)
    tn = np.sum(~pos & ~alert)
    pod = tp / max(tp + fn, 1)
    far = fp / max(fp + tn, 1)
    return dict(n_pos=int(pos.sum()), fnr=1 - pod, pod=pod, far=far, tss=pod - far,
                alert_rate=alert.mean(), precision=tp / max(tp + fp, 1))


class ConformalPI(Controller):
    """Conformal PID control (Angelopoulos, Candes and Tibshirani, NeurIPS 2023) without a
    scorecaster, run on revealed level-l positives as DR-ACI is. The P term is the quantile
    tracking step (same step eta as DR-ACI); the I term is the saturating integrator of the
    published code: I_t = KI tan(x log t / (Csat t)), x = sum_{k<=t} (m_k - alpha), with
    Csat = (2/pi)(ceil(log(T) delta) - 1/log(T)), delta = 0.01 and KI = score range (1 for
    the calibrated scores used here). Threshold = P state - I_t (more misses lower it).
    Outside (-pi/2, pi/2) the tangent saturates to +-inf, i.e. alert always / never."""

    def __init__(self, tau1, eta, alpha, T, KI=1.0, delta=0.01):
        super().__init__(len(tau1))
        self.p = np.array(tau1, float).copy()
        self.tau = self.p.copy()
        self.eta = np.broadcast_to(np.asarray(eta, float), self.tau.shape).copy()
        self.alpha = np.broadcast_to(np.asarray(alpha, float), self.tau.shape).copy()
        T = np.broadcast_to(np.asarray(T, float), self.tau.shape)
        self.Csat = 2 / np.pi * (np.ceil(np.log(T) * delta) - 1 / np.log(T))
        self.KI = KI
        self.x = np.zeros(self.L); self.n = np.zeros(self.L)

    def on_reveal(self, i, S, c, A):
        for l in range(self.L):
            if c[i] >= l + 1:
                m = 1.0 if A[i] < l + 1 else 0.0
                self.p[l] -= self.eta[l] * (m - self.alpha[l])
                self.x[l] += m - self.alpha[l]; self.n[l] += 1
                t = self.n[l] + 1                      # log t > 0 from the first update
                arg = self.x[l] * np.log(t) / (self.Csat[l] * t)
                I = np.sign(arg) * np.inf if abs(arg) >= np.pi / 2 else self.KI * np.tan(arg)
                self.tau[l] = self.p[l] - I


class DtACI(Controller):
    """Dynamically tuned ACI (Gibbs and Candes, JMLR 2024, Algorithm 2, deterministic
    average), run on revealed level-l positives with the calibrated scores U, for which the
    expert miss level alpha^k is itself the threshold (U is the calibration ECDF of positive
    scores, so the alpha-quantile of calibration positives is alpha). beta = U of the revealed
    positive; expert k misses iff alpha^k > beta. Published defaults: gamma grid
    {0.001,...,0.128}, |I| = 500, sigma = 1/(2|I|),
    eta = sqrt(3/|I|) sqrt((log(k|I|)+2)/((1-alpha)^2 alpha^2))."""

    G = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128])

    def __init__(self, tau1, alpha, I=500):
        super().__init__(len(tau1))
        self.alpha = np.broadcast_to(np.asarray(alpha, float), (self.L,)).copy()
        k = len(self.G)
        self.a = np.tile(np.asarray(tau1, float)[:, None], (1, k))
        self.w = np.ones((self.L, k))
        self.sigma = 1 / (2 * I)
        self.eta_w = np.sqrt(3 / I) * np.sqrt((np.log(k * I) + 2) / ((1 - self.alpha) ** 2 * self.alpha ** 2))
        self.tau = np.array(tau1, float).copy()

    def on_reveal(self, i, S, c, A):
        for l in range(self.L):
            if c[i] >= l + 1:
                b = float(S[i, l]); al = self.alpha[l]; a = self.a[l]
                d = b - a
                loss = al * d - np.minimum(0, d)
                err = (a > b).astype(float)
                self.a[l] = a + self.G * (al - err)
                wb = self.w[l] * np.exp(-self.eta_w[l] * loss)
                Wb = wb.sum()
                w = (1 - self.sigma) * wb + Wb * self.sigma / len(self.G)
                # only the ratios of the weights enter the output, so renormalising each step
                # leaves the algorithm unchanged and avoids underflow on long streams
                self.w[l] = w / w.sum()
                p = self.w[l]
                self.tau[l] = float(np.sum(p * self.a[l]))


# ---------------------------------------------------------------- compiled DR-ACI
def _jit(f):
    return nb.njit(cache=True)(f) if nb is not None else f


@_jit
def _wquant(v, w, n, alpha):
    """Weighted alpha quantile: smallest v with sum of weights up to it above alpha times the total."""
    o = np.argsort(v[:n]); tot = alpha * w[:n].sum(); cw = 0.0
    for k in o:
        cw += w[k]
        if cw > tot:
            return v[k]
    return v[o[-1]]


@_jit
def _level(t, r, to, ro, x, w, higher, alpha, eta, tau1, cap, v0, w0, window, roll, T):
    """One level. x: log odds (roll = 0 or 1) or a score used as it is (roll = -1).
    The centre is the weighted alpha quantile of the log odds of the last `window` revealed
    positives, starting with the calibration positives v0 (weights w0, in reveal order);
    roll = 0 freezes it. Scores and decisions are fixed at issuance, so Theorems 1 to 4 apply."""
    n = len(t); A = np.zeros(n, np.bool_); path = np.empty(n); sc = np.empty(n); tau = tau1; j = 0
    c = 0.0; m0 = len(v0); bv = np.empty(window); bw = np.empty(window); cnt = 0; ptr = 0; dirty = False
    if roll >= 0:
        if roll == 0:
            c = _wquant(v0, w0, m0, alpha)
        else:
            for q in range(max(0, m0 - window), m0):
                bv[ptr] = v0[q]; bw[ptr] = w0[q]; ptr = (ptr + 1) % window; cnt = min(cnt + 1, window)
            c = _wquant(bv, bw, cnt, alpha)
    for k in range(n):
        i = to[k]
        while j < n and r[ro[j]] <= t[i]:
            q = ro[j]; j += 1
            if w[q] > 0:
                m = 0.0 if A[q] else 1.0
                tau = min(cap, tau - eta * w[q] * (m - alpha))
                if roll == 1:
                    bv[ptr] = x[q]; bw[ptr] = w[q]; ptr = (ptr + 1) % window; cnt = min(cnt + 1, window); dirty = True
        if dirty:
            c = _wquant(bv, bw, cnt, alpha); dirty = False
        s = x[i] if roll < 0 else 1.0 / (1.0 + np.exp(-(x[i] - c) / T))
        A[i] = (s >= tau) or higher[i]; path[i] = tau; sc[i] = s
    return A, path, sc


def run_draci(t, r, S, W, tau1, eta, alpha, cap=1.0, cal=None, window=1000, roll=-1, T=1.0):
    """DR-ACI level by level from the top (an alert at a higher level counts at every lower one).
    roll = -1: S are scores in [0, 1]. roll = 0/1: S are log odds, centered on the calibration
    positives / on the last `window` revealed positives; cal = [(v0, w0) per level].
    Returns alerts A, thresholds (n, L) and scores (n, L)."""
    S = np.asarray(S, float); W = np.asarray(W, float); n, L = S.shape
    t = np.asarray(t, float); r = np.asarray(r, float)
    to = np.argsort(t, kind="stable"); ro = np.argsort(r, kind="stable")
    A = np.zeros(n, int); P = np.empty((n, L)); Z = np.empty((n, L)); hi = np.zeros(n, bool)
    for l in range(L - 1, -1, -1):
        v0, w0 = (np.zeros(1), np.ones(1)) if cal is None else cal[l]
        if len(v0) == 0:                                    # level without calibration positives: silent
            P[:, l] = tau1[l]; Z[:, l] = 0.0; continue
        a, P[:, l], Z[:, l] = _level(t, r, to, ro, S[:, l], W[:, l], hi, float(alpha[l]), float(eta[l]), float(tau1[l]),
                                     float(cap), np.asarray(v0, float), np.asarray(w0, float), int(window), int(roll), float(T))
        A[a & (A == 0)] = l + 1
        hi = a
    return A, P, Z


def run_draci_reference(t, r, X, W, tau1, eta, alpha, cap, cal, window):
    """Plain Python version of run_draci(roll = 1), written from Algorithm 1; used in the tests."""
    n, L = X.shape; A = np.zeros(n, int); tau = np.array(tau1, float).copy()
    buf = [list(zip(*cal[l]))[-window:] for l in range(L)]

    def centre(b, al):
        b = sorted(b); tot = al * sum(w for _, w in b); cw = 0.0
        for v, w in b:
            cw += w
            if cw > tot:
                return v
        return b[-1][0]
    times = sorted(set(t.tolist())); pend = sorted(range(n), key=lambda i: r[i]); j = 0
    for rho in times:
        while j < n and r[pend[j]] <= rho:
            i = pend[j]; j += 1
            for l in range(L):
                if W[i, l] > 0:
                    tau[l] = min(cap, tau[l] - eta[l] * W[i, l] * ((A[i] < l + 1) - alpha[l]))
                    buf[l] = (buf[l] + [(X[i, l], W[i, l])])[-window:]
        c = [centre(buf[l], alpha[l]) for l in range(L)]
        for i in np.nonzero(t == rho)[0]:
            s = [1 / (1 + np.exp(-(X[i, l] - c[l]))) for l in range(L)]
            A[i] = max([l + 1 for l in range(L) if s[l] >= tau[l]], default=0)
    return A
