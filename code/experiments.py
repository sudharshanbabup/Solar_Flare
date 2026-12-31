"""
experiments.py
All alerting experiments reported in the paper. Writes results/stream_*.json and
results/series_*.npz (inputs of the figures).
  main     : 5 methods x 2 streams x 3 levels, SolarEdge seeds 0-2, alpha = 0.1, kappa = 0.1
  kappa    : burst budget sweep (DR-ACI)
  alpha    : target sweep (SC, RC, DR-ACI), with false-alarm cost
  latency  : extra label latency 0..72 h
  backbone : DR-ACI and SC with every backbone (seed 0)
  series   : time series for the figures (seed 0)
  adversary: tightness experiment for Proposition 1 / Theorem 1
"""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import stream as st
from dr_aci import DRACI, Static, run_stream, sc_threshold, inflight_load, _schedule, alert_levels

RES = st.RES
A0 = np.array([0.1, 0.1, 0.1])
K0 = 0.1
SEEDS = [0]           # the deployed hybrid is one model; seed robustness is in exp_seeds
ALPHAS = [round(a, 2) for a in np.arange(0.04, 0.301, 0.02)]


DEPLOYED = "Hybrid"   # 0.5 * mean(SolarEdge seeds 0-2) + 0.5 * logistic regression (chosen on 2014)


def pf(model=DEPLOYED, s=0):
    return os.path.join(RES, f"probs_{model}_s{s}.npz")


def make_hybrid():
    P = 0.5 * np.mean([np.load(pf("SolarEdge", s))["P"] for s in (0, 1, 2)], 0) + 0.5 * np.load(pf("LogReg", 0))["P"]
    np.savez_compressed(pf("Hybrid", 0), P=P.astype(np.float32))


def strip(res):
    return {k: v for k, v in res.items()}


def exp_main():
    out = []
    for s in SEEDS:
        S = st.build(pf(s=s))
        res, _ = st.run_all(S, A0, K0)
        out.append(res)
    json.dump(out, open(os.path.join(RES, "stream_main.json"), "w"), indent=1)
    return out


def exp_seeds():
    """Robustness: single SolarEdge seeds as the score (version 3 protocol)."""
    out = []
    for s in (0, 1, 2):
        res, _ = st.run_all(st.build(pf("SolarEdge", s)), A0, K0)
        out.append(res)
    json.dump(out, open(os.path.join(RES, "stream_seeds.json"), "w"), indent=1)


def exp_bootstrap(B=2000):
    """95% intervals by monthly block bootstrap of the deployed run (resampling months of the
    test period with replacement; the controller run itself is fixed)."""
    import pandas as pd
    Sr = np.load(os.path.join(RES, "series_seed0.npz"))
    rng = np.random.default_rng(0)
    out = {}
    for name, lev, meths in [("AR", 1, ["SC", "RC", "MACI", "PID", "PIDrank", "DtACI", "FixedTSS", "DRACI", "DRACIE", "DRACIrank", "DRACIErank"]), ("AR", 2, ["SC", "RC", "MACI", "PID", "PIDrank", "DtACI", "FixedTSS", "DRACI", "DRACIE", "DRACIrank", "DRACIErank"]),
                             ("FD", 2, ["SC", "RC", "MACI", "PID", "PIDrank", "DtACI", "FixedTSS", "DRACI", "DRACIE", "DRACIrank", "DRACIErank"])]:
        t = Sr[f"{name}_t"]; c = Sr[f"{name}_c"]; W = Sr[f"{name}_W"][:, lev - 1]
        mon = pd.to_datetime(np.round(t * 3600).astype(np.int64), unit="s").to_period("M").astype(str).values
        months, inv = np.unique(mon, return_inverse=True)
        pos = c >= lev
        for m in meths:
            A = Sr[f"{name}_{m}_A"]; miss = pos & (A < lev); fa = ~pos & (A >= lev)
            agg = np.stack([np.bincount(inv, x, len(months)) for x in
                            [miss.astype(float), pos.astype(float), fa.astype(float), (~pos).astype(float), W * miss, W * pos]], 1)
            q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            res = {}
            for ph, (y0, y1) in [("all", (2015, 2024))] + list(st.PHASES.items()):
                mk = np.array([y0 <= int(mo[:4]) <= y1 for mo in months])
                ag = agg[mk]
                sam = rng.integers(0, len(ag), size=(B, len(ag)))
                tot = ag[sam].sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mr, far, ev = tot[:, 0] / tot[:, 1], tot[:, 2] / tot[:, 3], tot[:, 4] / tot[:, 5]
                res[ph] = dict(mr=q(mr[np.isfinite(mr)]), far=q(far), ev=q(ev[np.isfinite(ev)]))
            out[f"{name}-{'CMX'[lev-1]}-{m}"] = dict(res["all"], phases=res)
    json.dump(out, open(os.path.join(RES, "bootstrap.json"), "w"), indent=1)


def exp_kappa():
    out = {}
    for s in SEEDS:
        S = st.build(pf(s=s))
        for kap in [0.025, 0.05, 0.1, 0.2, 0.4]:
            res, _ = st.run_all(S, A0, kap, methods_subset=["DR-ACI", "DR-ACI-E"])
            out.setdefault(str(kap), []).append(res)
    json.dump(out, open(os.path.join(RES, "stream_kappa.json"), "w"), indent=1)


def exp_alpha():
    out = {}
    for s in SEEDS:
        S = st.build(pf(s=s))
        for a in ALPHAS:
            res, _ = st.run_all(S, np.full(3, a), K0, methods_subset=["SC", "RC", "PID", "PID-rank", "DtACI", "DR-ACI", "DR-ACI-E"])
            out.setdefault(str(a), []).append(res)
    json.dump(out, open(os.path.join(RES, "stream_alpha.json"), "w"), indent=1)


def exp_latency():
    out = {}
    for s in SEEDS:
        for lat in [0, 24, 48, 72]:
            S = st.build(pf(s=s), latency_h=lat)
            res, _ = st.run_all(S, A0, K0, methods_subset=["SC", "DR-ACI", "DR-ACI-E"])
            out.setdefault(str(lat), []).append(res)
    json.dump(out, open(os.path.join(RES, "stream_latency.json"), "w"), indent=1)


def exp_backbone():
    out = {}
    for m in ["LogReg", "CNN", "LSTM", "Transformer", "SolarEdge", "Hybrid"]:
        f = pf(m, 0)
        if not os.path.exists(f):
            continue
        S = st.build(f)
        res, _ = st.run_all(S, A0, K0, methods_subset=["SC", "DR-ACI", "DR-ACI-E"])
        out[m] = res
    json.dump(out, open(os.path.join(RES, "stream_backbone.json"), "w"), indent=1)


def exp_series():
    for s in SEEDS:
        _series(s)


def _series(seed):
    """Time series for figures."""
    S = st.build(pf(s=seed))
    res, paths = st.run_all(S, A0, K0, record=True)
    arrays = {}
    for name in ["FD", "AR"]:
        te = S[name]["test"]
        arrays[f"{name}_t"] = te["t"]
        arrays[f"{name}_c"] = te["c"]
        for (nm, meth), (pt, ptau, A) in ((k, v) for k, v in paths.items() if len(k) == 2):
            if nm != name:
                continue
            key = meth.replace("-", "")
            arrays[f"{name}_{key}_A"] = A
            arrays[f"{name}_{key}_pt"] = pt
            arrays[f"{name}_{key}_tau"] = ptau
        # reveal-order miss sequence for DR-ACI without lift (Theorem 1 check), per level
        A = paths[(name, "DR-ACI")][2]
        inst, rev, iss = _schedule(te["t"], te["r"])
        order = [i for k in range(len(inst)) for i in rev[k]]
        for l in range(3):
            ids = np.array([i for i in order if te["c"][i] >= l + 1], int)
            arrays[f"{name}_L{l+1}_revmiss"] = (A[ids] < l + 1).astype(np.int8)
        arrays[f"{name}_eta"] = np.array(res[name]["_eta"])
        arrays[f"{name}_Q"] = np.array([res[name]["DR-ACI"][lv]["Q"] for lv in st.LEVELS])
        cal = S[name]["cal"]
        arrays[f"{name}_tau1"] = np.array([sc_threshold(cal["S"][cal["c"] >= l + 1, l], 0.1)
                                           for l in range(3)])
        arrays[f"{name}_W"] = te["W"]
    np.savez_compressed(os.path.join(RES, f"series_seed{seed}.npz"), **arrays)
    json.dump(res, open(os.path.join(RES, f"stream_series_seed{seed}.json"), "w"), indent=1)


def exp_windows():
    """Worst miss rate over any block of K consecutive revealed positives (reveal order),
    for each method, with the block bound of Theorem 2 (U = CAP, no lift)."""
    from dr_aci import _schedule
    S = np.load(os.path.join(RES, "series_seed0.npz"))
    res = json.load(open(os.path.join(RES, "stream_series_seed0.json")))
    out = {}
    for name, lev in [("AR", 1), ("AR", 2), ("FD", 2)]:
        t = S[f"{name}_t"]; c = S[f"{name}_c"]
        r = t + 24.0
        inst, rev, iss = _schedule(t, r)
        order = np.array([i for k in range(len(inst)) for i in rev[k] if c[i] >= lev], int)
        n = len(order)
        Ks = np.unique(np.round(np.logspace(np.log10(50), np.log10(n), 30)).astype(int))
        # also the length of the decline (2015-2018) in positives: the natural block to certify
        yr = pd.to_datetime(np.round(t[order] * 3600).astype(np.int64), unit="s").year.values
        n_dec = int((yr <= 2018).sum())
        Ks = np.unique(np.concatenate([Ks, [n_dec]]))
        row = {"K": Ks.tolist()}
        for m in ["FixedTSS", "SC", "RC", "MACI", "PID", "PIDrank", "DtACI", "DRACI", "DRACIrank"]:
            A = S[f"{name}_{m}_A"]
            miss = (A[order] < lev).astype(float)
            cs = np.concatenate([[0], np.cumsum(miss)])
            row[m] = [float(np.max(cs[K:] - cs[:-K]) / K) for K in Ks]
        eta = res[name]["_eta"][lev - 1]
        Q = res[name]["DR-ACI"][st.LEVELS[lev - 1]]["Q"]
        row["bound"] = [float(0.1 + (st.CAP + eta * 0.9 * Q) / (eta * K)) for K in Ks]
        row["eta"], row["Q"], row["n"], row["n_decline"] = eta, Q, n, n_dec
        out[f"{name}-{'CMX'[lev - 1]}"] = row
    json.dump(out, open(os.path.join(RES, "windows.json"), "w"), indent=1)


def exp_value():
    """Cost-loss value (Murphy 1977; Richardson 2000) of each method's alerts. An alert costs
    C (protective action), a missed positive costs L. With r = C/L and base rate p,
    expense per forecast E = r * alert rate + miss rate * p (in units of L); climatology
    E_c = min(r, p); a perfect forecast E_p = r p. Value V = (E_c - E) / (E_c - E_p).
    The envelope is the best fixed threshold for each r chosen on the test data (hindsight)."""
    S = st.build(pf(s=0))
    Sr = np.load(os.path.join(RES, "series_seed0.npz"))
    rs = np.round(np.logspace(np.log10(0.01), np.log10(0.6), 40), 5)
    out = {"r": rs.tolist()}
    meths = ["FixedTSS", "SC", "RC", "MACI", "PID", "PIDrank", "DtACI", "DRACI", "DRACIE", "DRACIrank", "DRACIErank"]
    for name, lev in [("FD", 2), ("AR", 1), ("AR", 2)]:
        te = S[name]["test"]; c = te["c"]; pos = c >= lev; p = pos.mean()
        Ec, Ep = np.minimum(rs, p), rs * p
        row = {"p": float(p)}
        for m in meths:
            A = Sr[f"{name}_{m}_A"]; ar = (A >= lev).mean(); mr = (A[pos] < lev).mean()
            E = rs * ar + mr * p
            row[m] = ((Ec - E) / (Ec - Ep)).tolist()
            row[m + "_cost"] = E.tolist()
        u = te["P"][:, lev - 1]
        ths = np.unique(np.quantile(u, np.linspace(0, 1, 801)))
        ars = np.array([(u >= th).mean() for th in ths]); mrs = np.array([(u[pos] < th).mean() for th in ths])
        Eo = np.min(rs[:, None] * ars[None, :] + mrs[None, :] * p, 1)
        row["Envelope"] = ((Ec - Eo) / (Ec - Ep)).tolist()
        out[f"{name}-{'CMX'[lev - 1]}"] = row
    json.dump(out, open(os.path.join(RES, "value.json"), "w"), indent=1)


def exp_frontier():
    """Hindsight oracle: one static threshold chosen on the test stream itself (not
    deployable). Sweeping it traces the best achievable (miss rate, FAR) pairs."""
    out = {}
    for s in SEEDS:
        S = st.build(pf(s=s))
        for name, l in [("AR", 0), ("AR", 1), ("AR", 2), ("FD", 1), ("FD", 2)]:
            te = S[name]["test"]; u = te["P"][:, l]; pos = te["c"] >= l + 1; w = te["W"][:, l]
            rows = []
            for th in np.unique(np.quantile(u[pos], np.linspace(0.0, 0.6, 121))):
                a = u >= th
                rows.append(dict(mr=float(np.mean(~a[pos])), evmr=float(np.sum(w * (~a & pos)) / np.sum(w)),
                                 far=float(np.mean(a[~pos]))))
            out.setdefault(f"{name}-{'CMX'[l]}", []).append(rows)
    json.dump(out, open(os.path.join(RES, "frontier.json"), "w"), indent=1)


def exp_scale():
    """Sensitivity to the window of the centre, the pooling weight and a temperature."""
    S = st.build(pf(s=0)); out = {"window": {}, "omega": {}, "T": {}}; ms = ["DR-ACI", "DR-ACI-E"]
    for w in (250, 500, 1000, 2000, 4000):
        out["window"][str(w)] = st.run_all(S, A0, K0, methods_subset=ms, window=w)[0]
    for om in (0.1, 0.25, 0.5, 1.0):
        out["omega"][str(om)] = st.run_all(S, A0, K0, methods_subset=ms, omega=om)[0]
    for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        out["T"][str(T)] = st.run_all(S, A0, K0, methods_subset=ms, scale_t=T)[0]
    json.dump(out, open(os.path.join(RES, "stream_scale.json"), "w"), indent=1)


def exp_adversary(trials=300, seed=1):
    """Adaptive adversary against DR-ACI (single level): bursts of P simultaneous positives
    scored just below tau whenever tau > 0. Records excess*K at the end versus Q."""
    rng = np.random.default_rng(seed)
    rows = []
    for P in [1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64]:
        for tr in range(40):
            alpha, eta, tau1 = 0.1, 0.01, 0.01     # tau1/eta = 1 so the Q term dominates
            ctrl = DRACI([tau1], [eta], [alpha])
            n_b = 40
            t = np.repeat(np.arange(n_b) * 30.0, P)             # bursts 30 h apart
            r = t + rng.uniform(1.0, 24.0, size=len(t))           # delay <= 24 h
            c = np.ones(len(t), int)
            S = np.zeros((len(t), 1))
            A = np.full(len(t), -1)
            inst, rev, iss = _schedule(t, r)
            for k in range(len(inst)):
                for i in rev[k]:
                    ctrl.on_reveal(i, S, c, A)
                for i in iss[k]:
                    S[i, 0] = max(0.0, ctrl.tau[0] - 1e-9) if ctrl.tau[0] > 0 else rng.uniform()
                    A[i] = alert_levels(S[i], ctrl.tau)
            Q = inflight_load(t, r, c >= 1)
            order = [i for k in range(len(inst)) for i in rev[k]]
            m = (A[order] < 1).astype(float)
            K = len(m)
            # worst prefix: Theorem 1 holds for every K, so report max_K (misses_K - alpha K)
            ex = np.max(np.cumsum(m) - alpha * np.arange(1, K + 1))
            rows.append(dict(P=P, Q=Q, K=K, excessK=float(ex),
                             upper=tau1 / eta + (1 - alpha) * Q, lower=(1 - alpha) * Q - alpha))
    json.dump(rows, open(os.path.join(RES, "adversary.json"), "w"), indent=1)


if __name__ == "__main__":
    which = sys.argv[1:] or ["hybrid", "main", "seeds", "kappa", "alpha", "latency", "backbone", "series", "frontier",
                             "bootstrap", "adversary", "windows", "scale", "value"]
    for w in which:
        print("running", w, flush=True)
        (make_hybrid if w == "hybrid" else globals()["exp_" + w])()
    print("done")
