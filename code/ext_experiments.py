"""ext_experiments.py: alert layer on two further streams, with the same methods, target
(alpha = 0.1) and step rule (kappa = 0.1) as the main experiments.
  c23  : full disk, decline of cycle 23 (2002-2008), X-ray only score (c23_build.py),
         calibration 2001.
  swpc : NOAA SWPC day-one M and X flare probabilities (RSGA, swpc_parse.py) as the score,
         one forecast per day issued at 2200 UT for the next UT day, label revealed at the end
         of that day (26 h). Tests: 2015-2024 (calibration 2014, labels as in the main study)
         and 2002-2008 (calibration 2001, NOAA flare list).
Writes results/stream_c23.json, results/stream_swpc.json and per-year miss rates."""
import json, os, sys
import numpy as np, pandas as pd
import stream as st
from dr_aci import run_stream, sc_threshold
RES = st.RES; A0 = np.array([0.1, 0.1, 0.1]); K0 = 0.1; H = 3600
METHODS = st.MAIN + st.ABL


def ecdf_U(Scal, ccal, S):
    F = [st.ECDF(Scal[ccal >= l + 1, l]) for l in range(3)]
    return np.stack([F[l](S[:, l]) for l in range(3)], 1)


def make_stream(t_sec, c, Sraw, cal, test, fl, reveal_h):
    t_sec = np.asarray(t_sec, np.int64)
    kc = (t_sec >= st.ts(cal[0])) & (t_sec < st.ts(cal[1]) - 24 * H)
    kt = (t_sec >= st.ts(test[0])) & (t_sec < st.ts(test[1]))
    U = ecdf_U(Sraw[kc], c[kc], Sraw)
    out = {}
    for nm, k in [("cal", kc), ("test", kt)]:
        d = dict(t=t_sec[k] / H, r=t_sec[k] / H + reveal_h, U=U[k], P=Sraw[k], c=c[k])
        d["W"], d["E"] = st.event_weights(t_sec[k], c[k], None, fl)
        out[nm] = d
    return {"FD": out}


def summarize(S, res, paths, years):
    te = S["FD"]["test"]; c = te["c"]
    yr = pd.to_datetime(np.round(te["t"] * H).astype(np.int64), unit="s").year.values
    out = {"_eta": res["FD"]["_eta"], "_var": res["FD"]["_var"], "n_hours": int(len(c))}
    for (nm, m), (pt, ptau, A) in ((k, v) for k, v in paths.items() if len(k) == 2):
        row = {}
        for lev in (2, 3):
            L = "CMX"[lev - 1]; r = res["FD"][m][L]
            pos = c >= lev
            yy = {}
            for Y in years:
                k = yr == Y; n = int((pos & k).sum())
                yy[str(Y)] = dict(n=n, mr=float(((A < lev) & pos & k).sum() / n) if n else None,
                                  ev=float(np.sum(te["W"][k, lev - 1] * ((A < lev) & pos)[k]) / max(np.sum(te["W"][k, lev - 1]), 1e-12)) if n else None)
            if r["n_pos"] == 0:
                continue
            row[L] = dict(mr=r["fnr"], far=r["far"], ev_mr=r["ev_fnr"], detect=r["ev_detect"], n_pos=r["n_pos"],
                          n_events=r["n_events"], Q=r["Q"], bound=r.get("bound"), wmr=r.get("wmr"), wmr_lower=r.get("wmr_lower"),
                          lifts=r["lifts"], worst300=r["worst_roll_fnr"], yearly=yy)
        out[m] = row
    return out


def oracle(te, levs):
    """FAR of the best fixed threshold chosen on the test stream at a miss rate of 0.1."""
    o = {}
    for lev in levs:
        p = te["P"][:, lev - 1]; pos = te["c"] >= lev; w = te["W"][:, lev - 1]
        i = np.argsort(p, kind="stable"); cw = np.cumsum(w[i]) / w.sum()
        th, the = np.quantile(p[pos], 0.1, method="higher"), p[i][np.searchsorted(cw, 0.1)]
        o["CMX"[lev - 1]] = dict(far=float((p[~pos] >= th).mean()), mr=float((p[pos] < th).mean()), far_e=float((p[~pos] >= the).mean()))
    return o


RS = np.round(np.logspace(np.log10(0.01), np.log10(0.6), 40), 5)


def value(c, paths, lev, U=None):
    """Cost-loss value V(r) of each method (see experiments.exp_value)."""
    pos = c >= lev; p = pos.mean(); Ec, Ep = np.minimum(RS, p), RS * p
    out = {"p": float(p)}
    for (nm, m), (pt, ptau, A) in ((k, v) for k, v in paths.items() if len(k) == 2):
        E = RS * (A >= lev).mean() + (A[pos] < lev).mean() * p
        out[m] = ((Ec - E) / (Ec - Ep)).tolist()
    if U is not None:
        u = U[:, lev - 1]; ths = np.unique(np.quantile(u, np.linspace(0, 1, 801)))
        ars = np.array([(u >= th).mean() for th in ths]); mrs = np.array([(u[pos] < th).mean() for th in ths])
        Eo = np.min(RS[:, None] * ars[None, :] + mrs[None, :] * p, 1)
        out["Envelope"] = ((Ec - Eo) / (Ec - Ep)).tolist()
    return out


OLD = {"c21": ("../data/old/c21_stream.npz", ("1981-01-01", "1982-01-01"), ("1982-01-01", "1986-09-01"), range(1982, 1987)),
       "c22": ("../data/old/c22_stream.npz", ("1991-01-01", "1992-01-01"), ("1992-01-01", "1996-09-01"), range(1992, 1997))}


def exp_old(tag):
    """Declines of cycle 21 (development) and cycle 22 (development)."""
    f, cal, test, years = OLD[tag]; d = np.load(f); k = d["valid"]
    S = make_stream(d["t"][k], d["y"][k].astype(int), d["P"][k], cal, test, (d["fl_t"], d["fl_c"], None), 24.0)
    res, paths = st.run_all(S, A0, K0, methods_subset=METHODS, record=True)
    out = summarize(S, res, paths, years); out["oracle"] = oracle(S["FD"]["test"], (2, 3))
    json.dump(out, open(os.path.join(RES, f"stream_{tag}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RES, f"series_{tag}.npz"), t=S["FD"]["test"]["t"], c=S["FD"]["test"]["c"],
                        **{m.replace("-", "") + "_A": paths[("FD", m)][2] for m in METHODS})
    return out


def exp_new():
    """Held out 2025 and 2026: full disk X-ray only stream and SWPC forecasts, calibrated on 2024.
    Scored once, after the method was frozen."""
    d = np.load("../data/new/c25d_stream.npz"); k = d["valid"]; fl = (d["fl_t"], d["fl_c"]); out = {}
    cal, test = ("2024-01-01", "2025-01-01"), ("2025-01-01", "2030-01-01")
    S = {"disk": make_stream(d["t"][k], d["y"][k].astype(int), d["P"][k], cal, test, (*fl, None), 24.0)["FD"]}
    f = pd.read_csv("../data/swpc/swpc_day1.csv", parse_dates=["day", "issue"])
    end = pd.Timestamp(int(d["t"].max()), unit="s").floor("D")
    g = f[(f.day >= cal[0]) & (f.day <= end)].reset_index(drop=True); c = np.minimum(swpc_labels(g.day, fl), 2)
    S["swpc"] = make_stream(g.issue.values.astype("datetime64[s]").astype(np.int64), c, np.column_stack([np.ones(len(g)), g.pM, g.pX]),
                            cal, test, (fl[0] - 2 * H, fl[1], None), 26.0)["FD"]
    for p in ("cal", "test"):
        S["swpc"][p]["U"][:, 2] = np.nan; S["swpc"][p]["P"][:, 2] = np.nan
    for nm, lv in (("disk", (2, 3)), ("swpc", (2,))):
        res, paths = st.run_all({"FD": S[nm]}, A0, K0, methods_subset=METHODS, record=True)
        out[nm] = summarize({"FD": S[nm]}, res, paths, range(2025, 2027)); out[nm]["oracle"] = oracle(S[nm]["test"], lv)
    out["end"] = str(end.date()); json.dump(out, open(os.path.join(RES, "stream_new.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RES, "streams", "stream_D25.npz"), **{f"{p}_{q}": S["disk"][p][q] for p in ("cal", "test") for q in "trcPUWE"})
    return out


def exp_c23():
    d = np.load("../data/c23/c23_stream.npz")
    k = d["valid"]
    S = make_stream(d["t"][k], d["y"][k].astype(int), d["P"][k], ("2001-01-01", "2002-01-01"),
                    ("2002-01-01", "2009-01-01"), (d["fl_t"], d["fl_c"], None), 24.0)
    res, paths = st.run_all(S, A0, K0, methods_subset=METHODS, record=True)
    out = summarize(S, res, paths, range(2002, 2009))
    out["value_M"] = value(S["FD"]["test"]["c"], paths, 2, S["FD"]["test"]["U"]); out["value_r"] = RS.tolist()
    out["oracle"] = oracle(S["FD"]["test"], (2, 3))
    json.dump(out, open(os.path.join(RES, "stream_c23.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RES, "series_c23.npz"), t=S["FD"]["test"]["t"], c=S["FD"]["test"]["c"],
                        **{m.replace("-", "") + "_A": paths[("FD", m)][2] for m in METHODS},
                        **{m.replace("-", "") + "_tau": paths[("FD", m)][1] for m in METHODS},
                        pt=paths[("FD", "DR-ACI")][0])
    return out


def swpc_labels(days, fl):
    pt, pc = fl
    a = days.values.astype("datetime64[s]").astype(np.int64)
    lo = np.searchsorted(pt, a, side="left"); hi = np.searchsorted(pt, a + 24 * H, side="left")
    return np.array([pc[i:j].max() if j > i else 0 for i, j in zip(lo, hi)], int)


def exp_swpc():
    f = pd.read_csv("../data/swpc/swpc_day1.csv", parse_dates=["day", "issue"])
    out = {}
    d23 = np.load("../data/c23/c23_stream.npz")
    for tag, cal, test, fl in [("2015-2024", ("2014-01-01", "2015-01-01"), ("2015-01-01", "2025-01-01"), st.goes_flares()),
                               ("2002-2008", ("2001-01-01", "2002-01-01"), ("2002-01-01", "2009-01-01"), (d23["fl_t"], d23["fl_c"]))]:
        g = f[(f.day >= cal[0]) & (f.day < test[1])].reset_index(drop=True)
        # M alerts only: X days count as M days, and the X level never alerts (so that the
        # few X days of a calibration year cannot set the M decision through the nesting)
        c = np.minimum(swpc_labels(g.day, fl), 2)
        # SWPC gives M and X only; the C column is a placeholder that always alerts
        Sraw = np.column_stack([np.ones(len(g)), g.pM.values, g.pX.values])
        t_issue = g.issue.values.astype("datetime64[s]").astype(np.int64)
        # the label of day d+1 is known at its end, 26 h after issuance; event weights use
        # the flare list restricted to the forecast day (window starts 2 h after issuance)
        S = make_stream(t_issue, c, Sraw, cal, test, (fl[0] - 2 * H, fl[1], None), 26.0)
        for part in ("cal", "test"):
            S["FD"][part]["U"][:, 2] = np.nan; S["FD"][part]["P"][:, 2] = np.nan
        res, paths = st.run_all(S, A0, K0, methods_subset=METHODS, record=True)
        y0, y1 = int(test[0][:4]), int(test[1][:4]) - 1
        out[tag] = summarize(S, res, paths, range(y0, y1 + 1))
        out[tag]["n_days"] = int(len(S["FD"]["test"]["c"]))
        out[tag]["value_M"] = value(S["FD"]["test"]["c"], paths, 2, S["FD"]["test"]["U"]); out[tag]["value_r"] = RS.tolist()
        te = S["FD"]["test"]; out[tag]["oracle"] = oracle(te, (2,))
        out[tag]["prob_levels"] = sorted(set(np.round(g.pM.values * 100).astype(int).tolist()))[:40]
    json.dump(out, open(os.path.join(RES, "stream_swpc.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    for w in sys.argv[1:] or ["c21", "c22", "c23", "swpc"]:
        print("running", w, flush=True); (exp_old(w) if w in OLD else globals()["exp_" + w]())
    print("done")
