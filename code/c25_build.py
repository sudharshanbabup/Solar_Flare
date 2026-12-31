"""
c25_build.py  [rule]
Builds the solar-cycle-25 test data (issuance 2018-12-30 .. 2024-12-29) with exactly the
preprocessing of build_dataset.py:
  region samples : JSOC SHARP keywords (hourly), signed-log, 24 h window, HC_ANGLE <= 70,
                   >= 18 of 24 steps observed; X-ray channel = xrs_map(log10(0.65 x GOES-16 flux)); 17 JSOC SHARP keywords
  region labels  : HEK flares attributed to HARPs (c25_common.attribute), class from the
                   matching GOES-16 peak x 0.65; y = -1 if the HARP record ends before t+24 h
  full-disk      : highest class of GOES-16 flares (x 0.65) peaking in (t, t+24 h]
Outputs in ../data/c25: ar_samples_c25.npz, harp_flares_c25.npz, fulldisk_labels_c25.npz
"""
import sys
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import c25_common as cc

RULE = sys.argv[1] if len(sys.argv) > 1 else "noaa+space"
T, H, MIN_OBS = 24, 24, 18
T0, T1 = pd.Timestamp("2018-12-30"), pd.Timestamp("2024-12-29")

J = pd.read_parquet(cc.JSOC)
J = J[J.t >= T0 - pd.Timedelta("3D")]
fl = cc.hek_flares(T0 - pd.Timedelta("2D"), T1 + pd.Timedelta("2D"))
print("HEK flares", len(fl), "matched to GOES-16", round(fl.matched.mean(), 3),
      "C/M/X", [(fl.c == k).sum() for k in (1, 2, 3)])
at = cc.attribute(fl, J, RULE)
at = at[at.c >= 1]
print("attributed C+ flares", len(at), "M+", int((at.c >= 2).sum()), "X", int((at.c >= 3).sum()))
np.savez_compressed(cc.C25 + "/harp_flares_c25.npz", harp=at.harp.values,
                    t=at.t.values.astype("datetime64[s]").astype(np.int64), c=at.c.values)

xr_h = cc.g16_hourly()
Xs, ys, ts, hs = [], [], [], []
for h, d in J.groupby("HARPNUM"):
    d = d.set_index("t").sort_index()
    grid = pd.date_range(d.index[0], d.index[-1], freq="1h")
    if len(grid) < T:
        continue
    hh = d.reindex(grid)
    feat = cc.slog(hh[cc.SHARP17].astype(float))
    obs = feat.notna().all(axis=1).values
    feat = feat.ffill(limit=2)
    tm = (hh["HC_ANGLE"].values <= 70.0) & obs
    xr = xr_h.reindex(grid).ffill(limit=2).values
    F = np.concatenate([feat.values, xr[:, None]], axis=1).astype(np.float32)
    nobs = np.convolve(obs.astype(int), np.ones(T, int), "valid")      # obs in window ending at i
    idx = np.arange(T - 1, len(grid))
    ok = tm[idx] & (nobs >= MIN_OBS) & (grid[idx] >= T0) & (grid[idx] <= T1)
    if not ok.any():
        continue
    W = sliding_window_view(F, (T, F.shape[1]))[:, 0]                   # (n-T+1, T, C)
    ev = at[at.harp == h]
    et, ec = ev.t.values, ev.c.values
    for i in idx[ok]:
        t = grid[i]
        known = t + pd.Timedelta(hours=H) <= grid[-1]
        k = (et > t.to_datetime64()) & (et <= (t + pd.Timedelta(hours=H)).to_datetime64())
        ys.append((int(ec[k].max()) if k.any() else 0) if known else -1)
        Xs.append(W[i - T + 1])
        ts.append(t.value // 10**9)
        hs.append(h)
X = np.stack(Xs).astype(np.float32)
y = np.array(ys, np.int8)
t = np.array(ts, np.int64)
o = np.argsort(t, kind="stable")
np.savez_compressed(cc.C25 + "/ar_samples_c25.npz", X=X[o], y=y[o], t=t[o], harp=np.array(hs)[o],
                    channels=np.array(cc.SHARP17 + ["LOG_XRS"]))
print("c25 region samples", X.shape, "classes", np.bincount(y[y >= 0], minlength=4), "unknown", int((y < 0).sum()))

hours = pd.date_range(T0, T1, freq="1h")
hs_ = hours.values.astype("datetime64[s]").astype(np.int64)
yfd = cc.fulldisk_labels(hs_)
np.savez_compressed(cc.C25 + "/fulldisk_labels_c25.npz", t=hs_, y=yfd)
print("c25 full-disk hours", len(hours), "classes", np.bincount(yfd, minlength=4))
