"""
fd_fusion.py
Full-disk score for the onboard alert. Features at hour t use only information an
onboard X-ray monitor and the regional backbone have at t:
  log1p(Lambda_l), l = C, M, X     regional total hazard (from the backbone)
  log1p(#eligible regions)
  persistence: indicators that a >=C, >=M, >=X flare peaked in (t-24 h, t]
  log10 GOES 1-8 A flux: mean of the last hour and max of the last 24 h
One logistic model per level, fitted on the validation half-year 2013-07..2013-12 where
the backbone is out of sample. Outputs monotone probabilities (running minimum).
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

RAW = os.environ.get("RAW", "../data/raw")
DATA = os.environ.get("DATA", "../data/proc")


def xrs_hourly(hours):
    f = os.path.join(DATA, "xrs_hourly.npz")
    if os.path.exists(f):
        d = np.load(f)
        if len(d["t"]) == len(hours) and np.all(d["t"] == hours):
            return d["last1h"], d["max24h"]
    x = pd.read_csv(os.path.join(RAW, "XRS_data/fixed_all_xrs_Jun19.csv"), parse_dates=["Timestamp"])
    s = np.log10(x.set_index("Timestamp")["B_AVG"].clip(lower=1e-9))
    if pd.to_datetime(hours[-1], unit="s") > pd.Timestamp("2019-01-01"):
        # cycle-25 extension: GOES-16 1-min flux x 0.65 from 2018-12-29 on (c25_common)
        import c25_common as cc
        g = np.log10(cc.g16_minute().clip(lower=1e-9))
        g = pd.Series(cc.xrs_map(g.values), index=g.index)
        cut = pd.Timestamp("2018-12-29")
        s = pd.concat([s[s.index < cut], g[g.index >= cut]])
    h1 = s.resample("1h", label="right", closed="right").mean()
    hm = s.resample("1h", label="right", closed="right").max()
    idx = pd.to_datetime(hours, unit="s")
    last1h = h1.reindex(idx).ffill(limit=3).fillna(-8.0).values
    max24 = hm.rolling(24, min_periods=1).max().reindex(idx).ffill(limit=3).fillna(-8.0).values
    np.savez_compressed(f, t=hours, last1h=last1h, max24h=max24)
    return last1h, max24


def features(Lam, nreg, yfd, hours):
    prev = np.zeros_like(yfd)
    prev[24:] = yfd[:-24]            # label of t-24 h = max class peaking in (t-24 h, t]
    last1h, max24 = xrs_hourly(hours)
    F = np.column_stack([np.log1p(Lam), np.log1p(nreg),
                         prev >= 1, prev >= 2, prev >= 3, last1h, max24]).astype(float)
    return F


def fit_predict(F, yfd, fit_mask):
    P = np.zeros((len(F), 3))
    mu, sd = F[fit_mask].mean(0), F[fit_mask].std(0) + 1e-9
    Z = (F - mu) / sd
    for l in range(3):
        yl = yfd[fit_mask] >= l + 1
        if yl.sum() < 5:              # too few events: fall back to the next lower level
            P[:, l] = P[:, l - 1]
            continue
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Z[fit_mask], yl)
        P[:, l] = m.predict_proba(Z)[:, 1]
    P[:, 1] = np.minimum(P[:, 1], P[:, 0])
    P[:, 2] = np.minimum(P[:, 2], P[:, 1])
    return P
