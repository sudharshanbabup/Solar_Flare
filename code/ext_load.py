"""helpers for export_figs.py: SWPC cumulative miss rate series (rerun of the rules of
ext_experiments.exp_swpc, M alerts only) for the decline of cycle 23 (2002-2008)."""
import numpy as np, pandas as pd
import ext_experiments as ex, stream as st

METH = ["Fixed-TSS", "SC", "PID", "DtACI", "DR-ACI"]


def swpc_series(cal=("2001-01-01", "2002-01-01"), test=("2002-01-01", "2009-01-01")):
    f = pd.read_csv("../data/swpc/swpc_day1.csv", parse_dates=["day", "issue"])
    d23 = np.load("../data/c23/c23_stream.npz"); fl = (d23["fl_t"], d23["fl_c"])
    g = f[(f.day >= cal[0]) & (f.day < test[1])].reset_index(drop=True)
    c = np.minimum(ex.swpc_labels(g.day, fl), 2)
    Sraw = np.column_stack([np.ones(len(g)), g.pM.values, g.pX.values])
    t = g.issue.values.astype("datetime64[s]").astype(np.int64)
    S = ex.make_stream(t, c, Sraw, cal, test, (fl[0] - 2 * 3600, fl[1], None), 26.0)
    for part in ("cal", "test"):
        S["FD"][part]["U"][:, 2] = np.nan; S["FD"][part]["P"][:, 2] = np.nan
    res, paths = st.run_all(S, ex.A0, ex.K0, methods_subset=METH, record=True)
    te = S["FD"]["test"]; pos = te["c"] >= 2
    when = pd.to_datetime(np.round(te["t"] * 3600).astype(np.int64), unit="s")
    out = {}
    for (nm, m), (pt, ptau, A) in ((k, v) for k, v in paths.items() if len(k) == 2):
        miss = (A < 2) & pos
        cm = pd.Series(np.cumsum(miss) / np.maximum(np.cumsum(pos), 1), index=when)
        q = cm.resample("QE").last().dropna()
        q = q[np.cumsum(pos)[np.searchsorted(when, q.index, side="right") - 1] >= 20]   # from 20 positives on
        out[m] = (q.index.year + q.index.dayofyear / 365.25, q.values)
    return out
