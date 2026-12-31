"""
tests_theory.py
Numerical verification of Theorem 1, Lemma 2, Remark 3 and Proposition 1
for the DR-ACI controller in dr_aci.py.
Run: python3 tests_theory.py
"""
import numpy as np
from dr_aci import (DRACI, _schedule, alert_levels, inflight_load, inflight_load_w, pool_weights, block_excess,
                    run_draci, run_draci_reference, run_stream)

rng = np.random.default_rng(0)


TEST_CAP = None   # Theorem 1, Corollaries 1 and 2 are checked with and without the cap U = 1


def simulate_adaptive(n_inst, L, D, eta, alpha, tau1, mode, rng, weighted=False):
    """Stream with batched issuances; scores may be chosen adaptively from the current
    thresholds (adversary). Returns per-forecast data plus the tau path."""
    t, c, S = [], [], []
    for k in range(n_inst):
        nb = rng.integers(0, 6)                 # batch of forecasts at instant k
        for _ in range(nb):
            t.append(float(k))
            c.append(int(rng.choice(L + 1, p=[0.5] + [0.5 / L] * L)))
    t = np.array(t)
    c = np.array(c)
    r = t + rng.uniform(1e-3, D, size=len(t))  # variable delays in (0, D]
    S = np.zeros((len(t), L))
    Wt = rng.uniform(0.05, 1.0, size=(len(t), L)) * (c[:, None] >= np.arange(1, L + 1)) if weighted else None
    ctrl = DRACI(tau1, eta, alpha, w=Wt, cap=TEST_CAP)
    A = np.full(len(t), -1)
    inst, rev, iss = _schedule(t, r)
    taus = [ctrl.tau.copy()]
    upd_order = [[] for _ in range(L)]          # forecast ids in update order per level
    for k in range(len(inst)):
        for i in rev[k]:
            ctrl.on_reveal(i, S, c, A)
            for l in range(L):
                if c[i] >= l + 1:
                    upd_order[l].append(i)
            taus.append(ctrl.tau.copy())
        for i in iss[k]:
            if mode == "random":
                S[i] = np.sort(rng.uniform(0, 1, L))[::-1]
            elif mode == "adversary":
                # positives get a score just below the current threshold when it is > 0
                for l in range(L):
                    if c[i] >= l + 1 and ctrl.tau[l] > 0:
                        S[i, l] = max(0.0, ctrl.tau[l] - 1e-9)
                    else:
                        S[i, l] = rng.uniform(0, 1)
            A[i] = alert_levels(S[i], ctrl.tau)
    return t, r, c, S, A, np.array(taus), upd_order, Wt


def check(mode, trials=200, weighted=False):
    worst_slack = np.inf
    worst_barrier = np.inf
    for trial in range(trials):
        L = 3
        D = rng.uniform(1, 30)
        eta = rng.uniform(0.005, 0.2, L)
        alpha = rng.uniform(0.02, 0.5, L)
        tau1 = rng.uniform(0, 1, L)
        t, r, c, S, A, taus, order, Wt = simulate_adaptive(400, L, D, eta, alpha, tau1, mode, rng, weighted)
        for l in range(L):
            pos = c >= l + 1
            ww = np.where(pos, Wt[:, l], 0.0) if weighted else pos.astype(float)
            Q = inflight_load_w(t, r, ww)
            ids = np.array(order[l], int)
            if ids.size == 0:
                continue
            m = (A[ids] < l + 1).astype(float)
            wk = ww[ids]
            K = np.cumsum(wk)                                   # weighted count of positives
            fnr = np.cumsum(wk * m) / K
            bound = alpha[l] + (tau1[l] + eta[l] * (1 - alpha[l]) * Q) / (eta[l] * K)
            worst_slack = min(worst_slack, np.min(bound - fnr))
            lb = -eta[l] * (1 - alpha[l]) * Q
            worst_barrier = min(worst_barrier, np.min(taus[:, l] - lb))
            # Corollary 1: all issued positives at the end (none unrevealed here) -> same
            # Remark 3: upper barrier on the top level
            if l == L - 1 and not weighted:
                ub = 1 + eta[l] * alpha[l] * Q
                assert np.max(taus[:, l]) <= ub + 1e-9, "upper barrier violated"
    print(f"[{mode}{' weighted' if weighted else ''}] min(bound - FNR_K) = {worst_slack:.4g} (must be >= 0); "
          f"min(tau - lower barrier) = {worst_barrier:.4g} (must be >= 0)")
    assert worst_slack >= -1e-9 and worst_barrier >= -1e-9


def proposition1(alpha=0.1, eta=0.05, tau1=0.3, P=20, K=200, D=24.0):
    """Reproduce the construction: excess*K >= (1-alpha)P - alpha."""
    tau = tau1
    misses = 0
    for _ in range(K - P):                 # phase 1, immediate reveals
        if tau <= tau1:
            m = 0                          # score 1 -> detected
        else:
            m = 1                          # score 0 -> missed (tau > 0)
        misses += m
        tau -= eta * (m - alpha)
    assert tau > 0
    misses += P                            # phase 2 burst, all missed (no update in between)
    tau -= eta * (1 - alpha) * P
    excess = misses / K - alpha
    lower = ((1 - alpha) * P - alpha) / K
    upper = (tau1 / eta + (1 - alpha) * P) / K
    print(f"[prop1] excess = {excess:.4f}, lower = {lower:.4f}, upper(Thm1) = {upper:.4f}")
    assert lower - 1e-12 <= excess <= upper + 1e-12


def check_lift(mode, trials=300, weighted=False):
    """Corollary 2 (dormancy lift): with R_K lifts among the first K updates,
    FNR_K <= alpha + (R_K + 1)(tau1 + eta(1-alpha)Q)/(eta K). Streams have long gaps without
    positives so that lifts occur; scores random or adversarial."""
    worst = np.inf
    nlift = 0
    for trial in range(trials):
        L = 3
        D = rng.uniform(1, 30); dorm = rng.uniform(5, 60)
        eta = rng.uniform(0.005, 0.2, L); alpha = rng.uniform(0.02, 0.5, L); tau1 = rng.uniform(0, 1, L)
        t, c = [], []
        k = 0.0
        while len(t) < 600:
            if rng.uniform() < 0.05:
                k += rng.uniform(50, 200)              # quiet gap longer than the dormancy
            for _ in range(rng.integers(0, 6)):
                t.append(k); c.append(int(rng.choice(L + 1, p=[0.5] + [0.5 / L] * L)))
            k += 1.0
        t = np.array(t); c = np.array(c)
        r = t + rng.uniform(1e-3, D, size=len(t))
        Wt = rng.uniform(0.05, 1.0, size=(len(t), L)) * (c[:, None] >= np.arange(1, L + 1)) if weighted else None
        ctrl = DRACI(tau1, eta, alpha, w=Wt, dormancy=dorm, cap=TEST_CAP)
        S = np.zeros((len(t), L)); A = np.full(len(t), -1)
        inst, rev, iss = _schedule(t, r)
        order = [[] for _ in range(L)]; Rk = [[] for _ in range(L)]
        for kk in range(len(inst)):
            ctrl.now = inst[kk]
            for i in rev[kk]:
                ctrl.on_reveal(i, S, c, A)
                for l in range(L):
                    if c[i] >= l + 1:
                        order[l].append(i); Rk[l].append(ctrl.resets[l])
            for i in iss[kk]:
                for l in range(L):
                    if mode == "adversary" and c[i] >= l + 1 and ctrl.tau[l] > 0:
                        S[i, l] = max(0.0, ctrl.tau[l] - 1e-9)
                    else:
                        S[i, l] = rng.uniform(0, 1)
                A[i] = alert_levels(S[i], ctrl.tau)
        nlift += ctrl.resets.sum()
        for l in range(L):
            pos = c >= l + 1
            ww = np.where(pos, Wt[:, l], 0.0) if weighted else pos.astype(float)
            Q = inflight_load_w(t, r, ww)
            ids = np.array(order[l], int)
            if ids.size == 0:
                continue
            m = (A[ids] < l + 1).astype(float); wk = ww[ids]; K = np.cumsum(wk)
            fnr = np.cumsum(wk * m) / K
            bound = alpha[l] + (np.array(Rk[l]) + 1) * (tau1[l] + eta[l] * (1 - alpha[l]) * Q) / (eta[l] * K)
            worst = min(worst, np.min(bound - fnr))
    print(f"[lift {mode}{' weighted' if weighted else ''}] lifts={nlift}, min(bound - FNR_K) = {worst:.4g} (must be >= 0)")
    assert worst >= -1e-9 and nlift > 0


def check_interval(mode, trials=300, weighted=False, lift=False):
    """Theorem 2 (threshold cap U): for every block B of consecutive updates,
    sum_B w(m - alpha) <= (U + eta(1-alpha)Q_w + R_B (tau1 + eta(1-alpha)Q_w)) / eta,
    with R_B the lifts inside B. Checked over all blocks of every run."""
    worst = np.inf
    nb = 0
    for trial in range(trials):
        L = 3
        D = rng.uniform(1, 30); U = 1.0
        eta = rng.uniform(0.005, 0.2, L); alpha = rng.uniform(0.02, 0.5, L); tau1 = rng.uniform(0, 1, L)
        t, c = [], []
        k = 0.0
        while len(t) < 500:
            if lift and rng.uniform() < 0.05:
                k += rng.uniform(50, 200)
            # regime switches so that thresholds hit the cap and the floor
            pr = [0.5] + [0.5 / L] * L
            for _ in range(rng.integers(0, 6)):
                t.append(k); c.append(int(rng.choice(L + 1, p=pr)))
            k += 1.0
        t = np.array(t); c = np.array(c)
        r = t + rng.uniform(1e-3, D, size=len(t))
        Wt = rng.uniform(0.05, 1.0, size=(len(t), L)) * (c[:, None] >= np.arange(1, L + 1)) if weighted else None
        ctrl = DRACI(tau1, eta, alpha, w=Wt, dormancy=rng.uniform(5, 60) if lift else None, cap=U)
        S = np.zeros((len(t), L)); A = np.full(len(t), -1)
        inst, rev, iss = _schedule(t, r)
        order = [[] for _ in range(L)]; lifted = [[] for _ in range(L)]
        phase = 0
        for kk in range(len(inst)):
            ctrl.now = inst[kk]
            if rng.uniform() < 0.01:
                phase = 1 - phase                     # switch between easy and adversarial scores
            for i in rev[kk]:
                before = ctrl.resets.copy()
                ctrl.on_reveal(i, S, c, A)
                for l in range(L):
                    if c[i] >= l + 1:
                        order[l].append(i); lifted[l].append(int(ctrl.resets[l] > before[l]))
            for i in iss[kk]:
                for l in range(L):
                    if mode == "adversary" and phase == 1 and c[i] >= l + 1 and ctrl.tau[l] > 0:
                        S[i, l] = max(0.0, ctrl.tau[l] - 1e-9)
                    elif mode == "adversary" and phase == 0 and c[i] >= l + 1:
                        S[i, l] = 1.0                 # easy phase drives tau up to the cap
                    else:
                        S[i, l] = rng.uniform(0, 1)
                A[i] = alert_levels(S[i], ctrl.tau)
        for l in range(L):
            pos = c >= l + 1
            ww = np.where(pos, Wt[:, l], 0.0) if weighted else pos.astype(float)
            Q = inflight_load_w(t, r, ww)
            ids = np.array(order[l], int)
            if ids.size < 2:
                continue
            m = (A[ids] < l + 1).astype(float); wk = ww[ids]
            ex = np.concatenate([[0], np.cumsum(wk * (m - alpha[l]))])
            lc = np.concatenate([[0], np.cumsum(lifted[l])])
            n = len(ids)
            I, J = np.triu_indices(n + 1, 1)                 # block = updates I..J-1
            lhs = ex[J] - ex[I]
            RB = lc[J] - lc[I]
            rhs = (U + eta[l] * (1 - alpha[l]) * Q + RB * (tau1[l] + eta[l] * (1 - alpha[l]) * Q)) / eta[l]
            worst = min(worst, np.min(rhs - lhs)); nb += len(I)
    print(f"[interval {mode}{' weighted' if weighted else ''}{' lift' if lift else ''}] blocks={nb}, min(bound - excess) = {worst:.4g} (must be >= 0)")
    assert worst >= -1e-9


def check_alarm(trials=2000):
    """Theorem 3 (alarm floor): tau_k >= min(theta, tau1) - eta (Q_w + c(theta)) for every theta <= U,
    with c(theta) the block excess of low scores. Random, drifting and adversarial streams."""
    worst, n = np.inf, 0
    for tr in range(trials):
        m = rng.integers(50, 500); t = np.sort(rng.integers(0, rng.integers(20, 400), m)).astype(float)
        r = t + rng.uniform(1e-3, rng.uniform(1, 40), m); c = rng.choice(4, m, p=[.4, .3, .2, .1])
        S = rng.random((m, 3)) ** rng.choice([.3, 1, 3])
        if tr % 3 == 0:
            S[t > np.median(t)] *= rng.uniform(.1, .9)           # drift: later scores are lower
        W = np.stack([(c >= l + 1) * (rng.uniform(.05, 1, m) if tr % 2 else 1.0) for l in range(3)], 1)
        W = pool_weights(c, W, rng.uniform(0, 1))
        a, e, t1 = rng.uniform(.02, .5, 3), rng.uniform(.002, .1, 3), rng.random(3)
        A, P, _ = run_draci(t, r, S, W, t1, e, a, 1.0)
        ctrl = DRACI(t1, e, a, w=W, cap=1.0); lo = t1.copy()
        assert (run_stream(ctrl, t, r, S, c) == A).all()          # compiled rule = reference
        o = np.argsort(r, kind="stable")
        for l in range(3):
            k = o[W[o, l] > 0]; Q = inflight_load_w(t, r, W[:, l])
            for th in rng.random(5):
                cc = block_excess(S[k, l], W[k, l], a[l], th)
                worst = min(worst, P[:, l].min() - (min(th, t1[l]) - e[l] * (Q + cc))); n += 1
                worst = min(worst, ctrl.tau[l] - (min(th, t1[l]) - e[l] * (Q + cc)))
    print(f"[alarm floor] {trials} streams, {n} levels, min(tau - floor) = {worst:.4g} (must be >= 0)")
    assert worst >= -1e-9


def check_rolling(trials=400):
    """Theorems 1 to 3 with the centre that follows revealed positives: the compiled rule equals the
    plain Python version of Algorithm 1, and the three bounds hold for the scores it produces."""
    w1 = w2 = w3 = np.inf
    for tr in range(trials):
        m = rng.integers(60, 300); t = np.sort(rng.integers(0, 150, m)).astype(float); r = t + rng.integers(1, 30, m) + (0 if tr % 2 else .5)
        c = rng.choice(4, m, p=[.4, .3, .2, .1]); X = rng.normal(0, 2, (m, 3)) - (t > 75)[:, None] * rng.uniform(0, 5)
        W = pool_weights(c, np.stack([(c >= l + 1) * (rng.uniform(.05, 1, m) if tr % 3 == 0 else 1.0) for l in range(3)], 1), .5)
        cal = [(rng.normal(0, 2, 30), rng.uniform(.1, 1, 30)) for _ in range(3)]; win = int(rng.integers(5, 60))
        a, e, t1 = rng.uniform(.05, .3, 3), rng.uniform(.005, .1, 3), np.full(3, .5)
        A, P, Z = run_draci(t, r, X, W, t1, e, a, 1.0, cal, win, 1)
        assert (A == run_draci_reference(t, r, X, W, t1, e, a, 1.0, cal, win)).all()
        o = np.argsort(r, kind="stable")
        for l in range(3):
            k = o[W[o, l] > 0]; w = W[k, l]; mi = (A[k] < l + 1).astype(float); Q = inflight_load_w(t, r, W[:, l])
            S_ = np.concatenate([[0], np.cumsum(w * (mi - a[l]))])
            w1 = min(w1, ((t1[l] + e[l] * (1 - a[l]) * Q) / e[l] - S_[1:]).min())
            w2 = min(w2, (1 + e[l] * (1 - a[l]) * Q) / e[l] - (S_ - np.minimum.accumulate(S_)).max())
            for th in rng.random(3):
                w3 = min(w3, P[:, l].min() - (min(th, .5) - e[l] * (Q + block_excess(Z[k, l], w, a[l], th))))
    print(f"[rolling centre] {trials} streams, compiled = reference; min slack Theorem 1 {w1:.3g}, Theorem 2 {w2:.3g}, Theorem 3 {w3:.3g}")
    assert min(w1, w2, w3) >= -1e-9


def check_pool(trials=2000):
    """Theorem 4 (pooling): with weights 1 on X and omega on M positives the pooled miss rate obeys
    Corollary 1, and MR_X <= the same bound whenever MR_M (at the X threshold) >= MR_X."""
    worst, wx, nd = np.inf, np.inf, 0
    for tr in range(trials):
        m = rng.integers(100, 600); t = np.sort(rng.integers(0, 300, m)).astype(float); r = t + rng.uniform(1e-3, 30, m)
        c = rng.choice(4, m, p=[.4, .3, .25, .05]); S = np.clip(rng.random((m, 3)) + .15 * (c == 3)[:, None] * (tr % 2), 0, 1)
        om = rng.uniform(.01, 1); W = pool_weights(c, np.stack([(c >= l + 1) * 1.0 for l in range(3)], 1), om)
        a, e, t1 = np.full(3, rng.uniform(.02, .4)), np.full(3, rng.uniform(.002, .1)), rng.random(3)
        A, P, _ = run_draci(t, r, S, W, t1, e, a, 1.0); w = W[:, 2]
        b = a[2] + (t1[2] + e[2] * (1 - a[2]) * inflight_load_w(t, r, w)) / (e[2] * w.sum())
        worst = min(worst, b - np.sum(w * (A < 3)) / w.sum())
        if (c == 3).any() and (A[c == 2] < 3).mean() >= (A[c == 3] < 3).mean():
            nd += 1; wx = min(wx, b - (A[c == 3] < 3).mean())
    print(f"[pooling] {trials} streams, min(bound - pooled MR) = {worst:.4g}; condition held in {nd}, min(bound - MR_X) = {wx:.4g}")
    assert worst >= -1e-9 and wx >= -1e-9


if __name__ == "__main__":
    check_rolling()
    check_alarm()
    check_pool()
    for md in ["random", "adversary"]:
        for wt in [False, True]:
            for lf in [False, True]:
                check_interval(md, trials=100, weighted=wt, lift=lf)
    for cap in [None, 1.0]:
        TEST_CAP = cap
        print("cap =", cap)
        for md in ["random", "adversary"]:
            check_lift(md)
            check_lift(md, weighted=True)
        check("random")
        check("adversary")
        check("random", weighted=True)
        check("adversary", weighted=True)
    TEST_CAP = None
    for P in [1, 5, 20, 60]:
        proposition1(P=P)
    print("all theory checks passed")
