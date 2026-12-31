"""
stream.py
Online alerting experiments on the real 2015-2018 test stream.

Two streams:
  FD : one full-disk forecast per hour. Raw score s_l(t) = 1 - prod_i (1 - p_il) over all
       regions eligible at t (past data only). Label: highest GOES class peaking in
       (t, t+24 h]; revealed at t + 24 h + latency (an onboard X-ray monitor can produce
       it without ground contact).
  AR : one forecast per eligible region and hour (labelled samples only). Revealed at
       t + 24 h + latency.
Scores are mapped to [0,1] per level with the ECDF of calibration-year (2014) positive
scores, u_l = F_l(s_l). The theory only needs u_l in [0,1].
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from dr_aci import (DRACI, ConformalPI, DtACI, Static, MarginalACI, RollingSC, run_stream, sc_threshold,
                    inflight_load, inflight_load_w, miss_stats, log_odds, centered_scale, pool_weights,
                    weighted_quantile_threshold, run_draci)
from train import splits, ts, DATA, RES
import fd_fusion

H = 3600.0
L = 3
LEVELS = ["C", "M", "X"]
# EXT=1 (default): the test stream runs on to the end of 2024. Issuances up to SWAN_END come
# from the SWAN archive; later ones from JSOC SHARP + GOES-16 (x 0.65) built by
# c25_build.py. EXT=0 reproduces the 2015-2018 stream of version 4.
EXT = os.environ.get("EXT", "1") == "1"
SWAN_END = "2018-12-29"   # GOES flare labels in the archive end on 2018-12-30
TEST_END = "2024-12-29" if EXT else SWAN_END
C25 = "../data/c25"
YEARS = range(2015, 2025)
CAP = 1.0                # threshold cap U of Theorem 2 (scores lie in [0, 1])
DORMANCY = 27 * 24.0     # one solar rotation (h): lift of version 12, kept for the ablation
OMEGA = 0.5              # weight of an M positive in the X level update (Theorem 4)
WINDOW = 1000            # revealed positives that set the centre of the log odds scale
SCALE_T = 1.0            # temperature of the centered log odds scale (1: none)
PHASES = {"decline 2015-18": (2015, 2018), "rise 2019-24": (2019, 2024)}


def _c25_file(probs_file):
    return probs_file.replace(".npz", "_c25.npz")


# ---------------------------------------------------------------- data
def load_ar(probs_file):
    d = np.load(os.path.join(DATA, "ar_samples.npz"))
    P = np.load(probs_file)["P"].astype(float)
    t, y, h = d["t"].astype(np.int64), d["y"].astype(int), d["harp"].astype(np.int64)
    if EXT:
        k = t <= ts(SWAN_END)
        c = np.load(os.path.join(C25, "ar_samples_c25.npz"))
        Pc = np.load(_c25_file(probs_file))["P"].astype(float)
        kc = c["t"] > ts(SWAN_END)
        t = np.concatenate([t[k], c["t"][kc]]); y = np.concatenate([y[k], c["y"][kc].astype(int)])
        h = np.concatenate([h[k], c["harp"][kc]]); P = np.concatenate([P[k], Pc[kc]])
    return t, y, P, h


def load_fd():
    fd = np.load(os.path.join(DATA, "fulldisk_labels.npz"))
    hours, yfd = fd["t"].astype(np.int64), fd["y"].astype(int)
    if EXT:
        k = hours <= ts(SWAN_END)
        c = np.load(os.path.join(C25, "fulldisk_labels_c25.npz"))
        kc = c["t"] > ts(SWAN_END)
        hours = np.concatenate([hours[k], c["t"][kc]]); yfd = np.concatenate([yfd[k], c["y"][kc].astype(int)])
    return hours, yfd


def harp_flares():
    hf = np.load(os.path.join(DATA, "harp_flares.npz"))
    t, c, h = hf["t"], hf["c"], hf["harp"]
    if EXT:
        k = t <= ts(SWAN_END) + 24 * 3600
        e = np.load(os.path.join(C25, "harp_flares_c25.npz"))
        ke = e["t"] > ts(SWAN_END) + 24 * 3600
        t = np.concatenate([t[k], e["t"][ke]]); c = np.concatenate([c[k], e["c"][ke]]); h = np.concatenate([h[k], e["harp"][ke]])
    return t, c, h


def fulldisk_scores(t_ar, P, hours):
    """Total hazard Lambda = -sum_i log(1 - p_i) over regions issued at each hour (0 if
    none eligible). It is a monotone function of 1 - prod(1 - p_i) but does not saturate
    in floating point when many regions are active, so ranks are preserved."""
    logq = np.log1p(-np.clip(P, 0, 1 - 1e-7))
    idx = np.searchsorted(hours, t_ar)
    ok = (idx < len(hours)) & (hours[np.minimum(idx, len(hours) - 1)] == t_ar)
    acc = np.zeros((len(hours), L))
    np.add.at(acc, idx[ok], -logq[ok])
    return acc


RAW = os.environ.get("RAW", "../data/raw")
_FL = None


def goes_flares():
    """GOES flare list (peak time in unix s, class 1..3), deduplicated."""
    global _FL
    if _FL is None:
        f = pd.read_csv(os.path.join(RAW, "integrated_flare_data/goes_flares_integrated.csv"),
                        usecols=["flare_id", "peak_time", "goes_class"], parse_dates=["peak_time"])
        f = f.drop_duplicates("flare_id")
        f["c"] = f["goes_class"].str[0].map({"C": 1, "M": 2, "X": 3}).fillna(0).astype(int)
        f = f[f.c > 0]
        pt, pc = f.peak_time.values.astype("datetime64[s]").astype(np.int64), f.c.values
        if EXT:
            import c25_common as cc
            g = cc.g16_flares(); g = g[g.c > 0]
            gt = g.peak_time.values.astype("datetime64[s]").astype(np.int64)
            k, kg = pt <= ts(SWAN_END) + 24 * 3600, gt > ts(SWAN_END) + 24 * 3600
            pt, pc = np.concatenate([pt[k], gt[kg]]), np.concatenate([pc[k], g.c.values[kg]])
        o = np.argsort(pt, kind="stable")
        _FL = (pt[o], pc[o])
    return _FL


def event_weights(t_sec, c, key=None, flares=None):
    """Attach each level-l positive forecast to the first flare of class >= l in its window
    (t, t+24 h] (same key, e.g. HARP, for region forecasts) and give it weight 1/n_e, where n_e
    is the number of positives in the stream attached to that flare. The weight is known when
    the label is revealed (the flare peaks inside the label window). Returns W (n,3), E (n,3)."""
    t_sec = np.asarray(t_sec, np.int64)
    W = np.zeros((len(t_sec), L)); E = np.full((len(t_sec), L), -1, np.int64)
    ft, fc, fk = flares
    for l in range(L):
        sel = fc >= l + 1
        pt, pk = ft[sel], (fk[sel] if fk is not None else np.zeros(sel.sum(), np.int64))
        o = np.lexsort((pt, pk)); pt, pk = pt[o], pk[o]
        kk = np.zeros(len(t_sec), np.int64) if key is None else np.asarray(key, np.int64)
        # composite sort key: (key, time)
        comp = pk.astype(np.float64) * 1e10 + pt
        q = kk.astype(np.float64) * 1e10 + t_sec
        j = np.searchsorted(comp, q, side="right")
        ok = (c >= l + 1) & (j < len(pt))
        ok[ok] &= (pk[j[ok]] == kk[ok]) & (pt[j[ok]] <= t_sec[ok] + 24 * 3600)
        E[ok, l] = j[ok]
        ids, cnt = np.unique(E[ok, l], return_counts=True)
        W[ok, l] = 1.0 / cnt[np.searchsorted(ids, E[ok, l])]
    return W, E


class ECDF:
    def __init__(self, v):
        self.v = np.sort(np.asarray(v, float))

    def __call__(self, s):
        return np.searchsorted(self.v, s, side="right") / max(len(self.v), 1)


def build(probs_file, latency_h=0.0, fd_mode="fusion", cal=("2014-01-01", "2015-01-01"), test=("2015-01-01", None)):
    """fd_mode: 'fusion' (regional hazard + onboard X-ray persistence, fd_fusion.py) or
    'lambda' (regional total hazard only)."""
    t_ar, y_ar, P, harp = load_ar(probs_file)
    hours, yfd = load_fd()
    Sfd = fulldisk_scores(t_ar, P, hours)
    if fd_mode == "fusion":
        nreg = fulldisk_scores(t_ar, np.full((len(t_ar), L), 1 - np.exp(-1.0)), hours)[:, 0]
        Ffd = fd_fusion.features(Sfd, nreg, yfd, hours)
        fit = (hours >= ts("2013-07-01")) & (hours < ts("2014-01-01") - 24 * 3600)
        Sfd = fd_fusion.fit_predict(Ffd, yfd, fit)
    t_end = test[1] or TEST_END
    h_ca = (hours >= ts(cal[0])) & (hours < ts(cal[1]) - 24 * 3600)
    h_te = (hours >= ts(test[0])) & (hours <= ts(t_end))
    streams = {}
    # full-disk
    F = [ECDF(Sfd[h_ca & (yfd >= l + 1), l]) for l in range(L)]
    U = np.stack([F[l](Sfd[:, l]) for l in range(L)], 1)
    streams["FD"] = dict(
        cal=dict(U=U[h_ca], P=Sfd[h_ca], c=yfd[h_ca], t=hours[h_ca] / H, r=hours[h_ca] / H + 24 + latency_h),
        test=dict(t=hours[h_te] / H, r=hours[h_te] / H + 24 + latency_h, U=U[h_te], P=Sfd[h_te], c=yfd[h_te]))
    # per region (labelled samples only)
    kca = (t_ar >= ts(cal[0])) & (t_ar < ts(cal[1]) - 24 * 3600) & (y_ar >= 0)
    kte = (t_ar >= ts(test[0])) & (t_ar <= ts(t_end)) & (y_ar >= 0)
    F = [ECDF(P[kca & (y_ar >= l + 1), l]) for l in range(L)]
    U = np.stack([F[l](P[:, l]) for l in range(L)], 1)
    streams["AR"] = dict(
        cal=dict(U=U[kca], P=P[kca], c=y_ar[kca], t=t_ar[kca] / H, r=t_ar[kca] / H + 24 + latency_h),
        test=dict(t=t_ar[kte] / H, r=t_ar[kte] / H + 24 + latency_h, U=U[kte], P=P[kte], c=y_ar[kte]))
    gt, gc = goes_flares()
    hft, hfc, hfh = harp_flares()
    for part in ["cal", "test"]:
        d = streams["FD"][part]
        d["W"], d["E"] = event_weights(np.round(d["t"] * H).astype(np.int64), d["c"], None, (gt, gc, None))
        d = streams["AR"][part]
        k = kca if part == "cal" else kte
        d["W"], d["E"] = event_weights(t_ar[k], y_ar[k], harp[k], (hft, hfc, hfh))
    return streams


# ---------------------------------------------------------------- methods
def tss_threshold(u, pos):
    cand = np.unique(np.quantile(u, np.linspace(0, 1, 401)))
    best, tb = -2, 0.5
    for th in cand:
        a = u >= th
        tss = (a & pos).sum() / max(pos.sum(), 1) - (a & ~pos).sum() / max((~pos).sum(), 1)
        if tss > best:
            best, tb = tss, th
    return tb


def level_weights(d, event, omega):
    """Update weights (n, L): per forecast (1 for positives) or per flare (1/n_e), with the M
    positives pooled into the X level at weight omega."""
    W = d["W"] if event else np.stack([(d["c"] >= l + 1).astype(float) for l in range(L)], 1)
    return pool_weights(d["c"], W, omega) if omega > 0 else W


def step(cal, W, alpha, kappa):
    """eta_l = kappa / ((1 - alpha_l) Q_cal,l): one burst of in flight misses moves the
    threshold by at most about kappa. Q_cal is the weighted load of the calibration year."""
    Q = np.array([inflight_load_w(cal["t"], cal["r"], W[:, l]) for l in range(L)])
    return kappa / ((1 - alpha) * np.where(Q > 0, Q, 1)), Q


# variants of the proposed rule: event weights, score scale, pooling, lift
VARIANTS = {                       # roll 1: centre follows revealed positives, 0: frozen, -1: rank scale
    "DR-ACI":          dict(event=False, roll=1, omega=OMEGA),
    "DR-ACI-E":        dict(event=True,  roll=1, omega=OMEGA),
    "DR-ACI-nopool":   dict(event=False, roll=1, omega=0.0),
    "DR-ACI-E-nopool": dict(event=True,  roll=1, omega=0.0),
    "DR-ACI-frozen":   dict(event=False, roll=0, omega=OMEGA),
    "DR-ACI-E-frozen": dict(event=True,  roll=0, omega=OMEGA),
    "DR-ACI-rank":     dict(event=False, roll=-1, omega=0.0),
    "DR-ACI-E-rank":   dict(event=True,  roll=-1, omega=0.0),
}
MAIN = ["Fixed-TSS", "SC", "RC", "RC-1000", "M-ACI", "PID", "PID-rank", "DtACI", "DR-ACI", "DR-ACI-E"]
ABL = ["DR-ACI-nopool", "DR-ACI-E-nopool", "DR-ACI-frozen", "DR-ACI-E-frozen", "DR-ACI-rank", "DR-ACI-E-rank"]


def make_methods(cal, alpha, kappa, W=500):
    """Baselines. All use the centered log odds scale except DtACI, which is defined on the quantile
    (rank) scale; conformal PID control is run on both scales. Static and rolling rules do not depend on the scale."""
    S, c = cal["S"], cal["c"]
    pos = [c >= l + 1 for l in range(L)]
    tau_sc = np.array([sc_threshold(S[pos[l], l], alpha[l]) for l in range(L)])
    tau_u = np.array([sc_threshold(cal["U"][pos[l], l], alpha[l]) for l in range(L)])
    tau_tss = np.array([tss_threshold(S[:, l], pos[l]) for l in range(L)])
    pi = np.array([p.mean() for p in pos])
    eta, _ = step(cal, level_weights(cal, False, 0.0), alpha, kappa)
    T = np.maximum([p.sum() for p in pos], 3)
    return {
        "Fixed-TSS": ("S", lambda: Static(tau_tss)),
        "SC": ("S", lambda: Static(tau_sc)),
        "RC": ("S", lambda: RollingSC([S[pos[l], l] for l in range(L)], alpha, W)),
        "RC-1000": ("S", lambda: RollingSC([S[pos[l], l] for l in range(L)], alpha, 1000)),
        "M-ACI": ("S", lambda: MarginalACI(tau_sc, eta, alpha, pi)),
        "PID": ("S", lambda: ConformalPI(tau_sc, eta, alpha, T=T)),
        "PID-rank": ("U", lambda: ConformalPI(tau_u, eta, alpha, T=T)),
        "DtACI": ("U", lambda: DtACI(tau_u, alpha)),
    }, eta, tau_sc


def rolling_fnr(A, c, t, level, win_pos=300):
    """Miss rate over sliding blocks of win_pos consecutive positives (issuance order)."""
    pos = np.nonzero(c >= level)[0]
    pos = pos[np.argsort(t[pos], kind="stable")]
    m = (A[pos] < level).astype(float)
    if len(m) < win_pos:
        return np.array([m.mean()]) if len(m) else np.array([np.nan])
    cs = np.concatenate([[0], np.cumsum(m)])
    return (cs[win_pos:] - cs[:-win_pos]) / win_pos


def evaluate(te, A, alpha, eta, tau1, Wu=None, R=None):
    """Metrics per level. Wu: update weights of the rule (None for baselines); then
      bound      : Theorem 1 / Corollary 1 (weighted miss rate of the updates, lift aware),
      wmr        : the miss rate that this bound controls,
      wmr_lower  : at the X level, miss rate at the X threshold over the pooled M positives
                   (Theorem 4 needs wmr_lower >= miss rate of X)."""
    R = np.zeros(L, int) if R is None else np.asarray(R)
    out = {}
    yr = pd.to_datetime(np.round(te["t"] * H).astype(np.int64), unit="s").year.values
    for l in range(L):
        lev = l + 1
        st = miss_stats(A, te["c"], lev)
        st["worst_roll_fnr"] = float(np.nanmax(rolling_fnr(A, te["c"], te["t"], lev)))
        pos = te["c"] >= lev; miss = (A < lev) & pos; fa = (A >= lev) & ~pos
        w = te["W"][:, l]; e = te["E"][:, l]
        st["Q"] = inflight_load(te["t"], te["r"], pos)
        if Wu is not None:
            wu = Wu[:, l]; K = wu.sum(); Qw = inflight_load_w(te["t"], te["r"], wu)
            st["Qw"], st["Kw"] = Qw, float(K)
            st["wmr"] = float(np.sum(wu * (A < lev)) / max(K, 1e-12))
            C = tau1[l] / eta[l] + (1 - alpha[l]) * Qw
            st["bound"] = float(alpha[l] + (R[l] + 1) * C / max(K, 1e-12))
            Cb = CAP / eta[l] + (1 - alpha[l]) * Qw
            st["block_bound"] = float(alpha[l] + Cb / max(K, 1e-12))
            low = (wu > 0) & ~pos
            if low.any():
                st["wmr_lower"] = float(np.sum(wu[low] * (A[low] < lev)) / wu[low].sum())
        st["lifts"] = int(R[l])
        def part(k):
            n = int((pos & k).sum())
            d = dict(n_pos=n, fnr=float((miss & k).sum() / n) if n else None,
                     far=float((fa & k).sum() / max((~pos & k).sum(), 1)),
                     ev_fnr=float(np.sum(w[k] * miss[k]) / max(np.sum(w[k]), 1e-12)))
            if Wu is not None:
                wu = Wu[k, l]; low = (wu > 0) & ~pos[k]
                d["Kw"] = float(wu.sum())
                d["block_bound"] = float(alpha[l] + (CAP / eta[l] + (1 - alpha[l]) * st["Qw"]) / max(wu.sum(), 1e-12))
                d["wmr"] = float(np.sum(wu * (A[k] < lev)) / max(wu.sum(), 1e-12))
                if low.any():
                    d["wmr_lower"] = float(np.sum(wu[low] * (A[k][low] < lev)) / wu[low].sum())
            return d
        st["yearly"] = {str(Y): part(yr == Y) for Y in np.unique(yr)}
        st["phases"] = {nm: part((yr >= a) & (yr <= b)) for nm, (a, b) in PHASES.items()}
        st["n_events"] = int(len(np.unique(e[pos & (e >= 0)])))
        st["ev_fnr"] = float(np.sum(w * miss) / max(np.sum(w), 1e-12))
        ke = pos & (e >= 0)
        hit = pd.Series(A[ke] >= lev).groupby(e[ke]).max()
        st["ev_detect"] = float(hit.mean()) if len(hit) else None
        out[LEVELS[l]] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in st.items()}
    return out


def run_all(streams, alpha, kappa, methods_subset=None, record=False, omega=None, scale_t=SCALE_T, window=WINDOW):
    """Runs the baselines and the variants of DR-ACI on every stream."""
    res, paths = {}, {}
    want = methods_subset or (MAIN + ABL)
    for name, D in streams.items():
        cal, te = D["cal"], D["test"]
        pos = [cal["c"] >= l + 1 for l in range(L)]
        LO, LOt = log_odds(cal["P"]), log_odds(te["P"])
        b0 = np.array([sc_threshold(LO[pos[l], l], alpha[l]) for l in range(L)])     # calibrated threshold
        cal["S"], te["S"] = centered_scale(cal["P"], b0, scale_t), centered_scale(te["P"], b0, scale_t)
        base, eta0, tau0 = make_methods(cal, alpha, kappa)
        res[name] = {"_eta": eta0.tolist(), "_tau1": tau0.tolist(), "_var": {}}
        for m in want:
            if m in base:
                key, mk = base[m]
                A, pt, ptau = run_stream(mk(), te["t"], te["r"], te[key], te["c"], record_tau=True)
                res[name][m] = evaluate(te, A, alpha, eta0, tau0)
            else:
                v = VARIANTS[m]; om = v["omega"] if (omega is None or v["omega"] == 0) else omega
                Wc, Wt = level_weights(cal, v["event"], om), level_weights(te, v["event"], om)
                eta, Q = step(cal, Wc, alpha, kappa); R = None
                if v["roll"] < 0:
                    X, cc = te["U"], None
                    tau1 = np.array([sc_threshold(cal["U"][pos[l], l], alpha[l]) for l in range(L)])
                else:
                    X, tau1 = LOt, np.full(L, 0.5); o = np.argsort(cal["r"], kind="stable"); cc = []
                    for l in range(L):
                        k = o[(Wc[o, l] > 0) & np.isfinite(LO[o, l])]; cc.append((LO[k, l], Wc[k, l]))
                A, pf, sf = run_draci(te["t"], te["r"], X, Wt, tau1, eta, alpha, CAP, cc, window, v["roll"], scale_t)
                pt, ix = np.unique(te["t"], return_index=True); ptau = pf[ix]
                if record:
                    paths[(name, m, "score")] = (sf, pf, Wt)
                res[name][m] = evaluate(te, A, alpha, eta, tau1, Wt, R)
                res[name]["_var"][m] = dict(eta=eta.tolist(), Qcal=Q.tolist(), tau1=tau1.tolist(), omega=float(om))
            if record:
                paths[(name, m)] = (pt, ptau, A)
    return res, paths


if __name__ == "__main__":
    pf = sys.argv[1]
    streams = build(pf)
    alpha = np.array([0.1, 0.1, 0.1])
    res, _ = run_all(streams, alpha, 0.1)
    print(json.dumps(res, indent=1)[:6000])
