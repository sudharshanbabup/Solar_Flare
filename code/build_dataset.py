"""
build_dataset.py
Builds the real-data samples used in the paper from the SWAN archive
(Angryk et al., Harvard Dataverse doi:10.7910/DVN/EBCFKM).

Per active region (HARP) and per issuance hour t we form
  X : 24 hourly steps x 25 channels (24 SHARP parameters + log10 GOES 1-8 A flux)
  y : highest flare class attributed to the HARP in (t, t+24 h]  (0: <C, 1: C, 2: M, 3: X)
We also build the full-disk label stream from the GOES flare list:
  yfd(t) : highest class of any GOES flare peaking in (t, t+24 h].

Eligibility at issuance (past data only): HARP within 70 deg of disk centre
(HC_ANGLE <= 70) with a complete SHARP record in the issuance hour, and at least 18 of
the 24 window steps observed.
Samples whose HARP record ends before t+24 h get y = -1 (label not observable).
"""
import glob
import os
import sys
import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "../data/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../data/proc"
os.makedirs(OUT, exist_ok=True)

SHARP = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX",
         "TOTFZ", "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT",
         "MEANGBZ", "MEANGBH", "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX",
         "EPSY", "EPSX", "R_VALUE"]
T = 24            # lookback steps (hours)
H = 24            # forecast horizon (hours)
MIN_OBS = 18      # minimum observed steps in the window
CLS = {"C": 1, "M": 2, "X": 3}


def slog(x):
    """signed log compression for heavy-tailed SHARP quantities"""
    return np.sign(x) * np.log10(1.0 + np.abs(x))


# ---------------------------------------------------------------- GOES XRS (hourly)
xrs = pd.read_csv(os.path.join(RAW, "XRS_data/fixed_all_xrs_Jun19.csv"),
                  parse_dates=["Timestamp"])
xrs["v"] = np.log10(xrs["B_AVG"].clip(lower=1e-9))
xrs = xrs.set_index("Timestamp")["v"]
# value at hour t = mean of log flux over (t-1h, t]
xrs_h = xrs.resample("1h", label="right", closed="right").mean()

# ---------------------------------------------------------------- per-HARP samples
files = sorted(glob.glob(os.path.join(RAW, "SWAN/partition*/*.csv")))
Xs, ys, ts, hs, part = [], [], [], [], []
n_harp_used = 0
seen = set()
for k, f in enumerate(files):
    harp = int(os.path.basename(f)[:-4])
    if harp in seen:          # a HARP can appear at partition borders; keep the first
        continue
    seen.add(harp)
    p = int(f.split("partition")[1].split("/")[0])
    d = pd.read_csv(f, sep="\t", parse_dates=["Timestamp"])
    d = d.drop_duplicates("Timestamp").set_index("Timestamp").sort_index()
    if len(d) < T:
        continue
    # flare events attributed to this HARP (12 min cadence rows)
    lab = np.zeros(len(d), dtype=np.int8)
    for c in ["C", "M", "X"]:
        lab = np.where(d[c + "FLARE"].fillna(0).values > 0, np.maximum(lab, CLS[c]), lab)
    ev = pd.Series(lab, index=d.index)
    ev = ev[ev > 0]
    last_t = d.index[-1]
    # hourly grid
    # hourly value at t = last valid 12-min record in (t - 1 h, t] (per column)
    hh = d.resample("1h", label="right", closed="right").last()
    grid = hh.index
    feat = slog(hh[SHARP].astype(float))
    obs = feat.notna().all(axis=1).values
    feat = feat.ffill(limit=2)
    # eligibility: region within 70 deg of disk centre (limits projection effects) and a
    # complete SHARP record in the issuance hour. (The archive's IS_TMFI flag is not used:
    # its definition is undocumented and it removes many valid on-disk records.)
    tm = (hh["HC_ANGLE"].values <= 70.0) & obs
    xr = xrs_h.reindex(grid).ffill(limit=2).values
    F = np.concatenate([feat.values, xr[:, None]], axis=1).astype(np.float32)
    used = False
    for i in range(T - 1, len(grid)):
        t = grid[i]
        if not tm[i] or not obs[i]:
            continue
        known = t + pd.Timedelta(hours=H) <= last_t   # label window fully observed
        if obs[i - T + 1:i + 1].sum() < MIN_OBS:
            continue
        w = F[i - T + 1:i + 1]
        e = ev[(ev.index > t) & (ev.index <= t + pd.Timedelta(hours=H))]
        Xs.append(w)
        # y = -1 marks a sample whose label window is not fully covered by the HARP
        # record; such samples are never used for training or scoring metrics, only as
        # inputs to the full-disk score (they are eligible at issuance using past data).
        ys.append((int(e.max()) if len(e) else 0) if known else -1)
        ts.append(t.value // 10**9)
        hs.append(harp)
        part.append(p)
        used = True
    n_harp_used += used
    if k % 400 == 0:
        print(f"{k}/{len(files)} files, {len(ys)} samples", flush=True)

X = np.stack(Xs).astype(np.float32)
y = np.array(ys, dtype=np.int8)
t = np.array(ts, dtype=np.int64)
order = np.argsort(t, kind="stable")
np.savez_compressed(os.path.join(OUT, "ar_samples.npz"), X=X[order], y=y[order],
                    t=t[order], harp=np.array(hs)[order], part=np.array(part)[order],
                    channels=np.array(SHARP + ["LOG_XRS"]))
print("AR samples", X.shape, "HARPs used", n_harp_used,
      "class counts", np.bincount(y[y >= 0], minlength=4), "unknown", int((y < 0).sum()))

# ---------------------------------------------------------------- full-disk labels
fl = pd.read_csv(os.path.join(RAW, "integrated_flare_data/goes_flares_integrated.csv"),
                 usecols=["flare_id", "peak_time", "goes_class"], parse_dates=["peak_time"])
fl = fl.drop_duplicates("flare_id")
fl["c"] = fl["goes_class"].str[0].map(CLS).fillna(0).astype(int)
fl = fl[fl.c > 0].sort_values("peak_time")
hours = pd.date_range("2010-05-02", "2018-12-30", freq="1h")
pk = fl.peak_time.values
cc = fl.c.values
yfd = np.zeros(len(hours), dtype=np.int8)
lo = np.searchsorted(pk, hours.values, side="right")
hi = np.searchsorted(pk, (hours + pd.Timedelta(hours=H)).values, side="right")
for j in range(len(hours)):
    if hi[j] > lo[j]:
        yfd[j] = cc[lo[j]:hi[j]].max()
np.savez_compressed(os.path.join(OUT, "fulldisk_labels.npz"),
                    t=hours.values.astype("datetime64[s]").astype(np.int64), y=yfd)
print("full-disk hours", len(hours), "class counts", np.bincount(yfd, minlength=4))
