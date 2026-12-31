"""
c25_check.py
Consistency checks on the 2017-07..2018-12 overlap between the SWAN archive (used for
training, calibration and the 2015-2018 test) and the sources used to extend the test to
2019-2024: JSOC SHARP keywords, GOES-16 XRS (x 0.65) and HEK flare locations.
Writes results/c25_check.json.
  1. SHARP features: JSOC vs SWAN for the same HARP and hour (after signed-log).
  2. Heliocentric angle from LAT_FWT/LON_FWT/CRLT_OBS vs SWAN HC_ANGLE.
  3. Hourly log X-ray flux: 0.65 x GOES-16 vs SWAN.
  4. Full-disk labels: GOES-16 flare list x 0.65 vs SWAN labels.
  5. Region attribution: HEK flares mapped to HARPs vs SWAN per-HARP flare flags.
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import c25_common as cc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = "../data/raw"
PROC = "../data/proc"
out = {}
O0, O1 = pd.Timestamp("2017-07-01"), pd.Timestamp("2018-12-29")

# ---- 1, 2: features and HC angle
J = pd.read_parquet(cc.JSOC)
J = J[(J.t >= O0) & (J.t < O1)]
harps = set(J.HARPNUM.unique())
rows = []
for f in sorted(glob.glob(os.path.join(RAW, "SWAN/partition5/*.csv"))):
    h = int(os.path.basename(f)[:-4])
    if h not in harps:
        continue
    d = pd.read_csv(f, sep="\t", usecols=["Timestamp", "HC_ANGLE"] + cc.SHARP, parse_dates=["Timestamp"])
    d = d[d.Timestamp.dt.minute == 0].drop_duplicates("Timestamp")
    j = J[J.HARPNUM == h]
    m = d.merge(j, left_on="Timestamp", right_on="t", suffixes=("_s", "_j"))
    if len(m):
        rows.append(m)
M = pd.concat(rows)
out["n_pairs"] = int(len(M))
out["n_harps"] = int(M.HARPNUM.nunique())
feat = {}
for c in cc.SHARP:
    a, b = cc.slog(M[c + "_s"].astype(float)), cc.slog(M[c + "_j"].astype(float))
    k = a.notna() & b.notna()
    feat[c] = dict(max_abs=float(np.abs(a[k] - b[k]).max()), median_abs=float(np.abs(a[k] - b[k]).median()),
                   frac_equal_1e3=float((np.abs(a[k] - b[k]) < 1e-3).mean()), n=int(k.sum()))
out["features"] = feat
k = M.HC_ANGLE_s.notna() & M.HC_ANGLE_j.notna()
dh = np.abs(M.HC_ANGLE_s[k] - M.HC_ANGLE_j[k])
out["hc_angle"] = dict(median_abs=float(dh.median()), p99_abs=float(dh.quantile(0.99)),
                       elig_agree=float(((M.HC_ANGLE_s[k] <= 70) == (M.HC_ANGLE_j[k] <= 70)).mean()))

# ---- 3: hourly log X-ray flux
x = pd.read_csv(os.path.join(RAW, "XRS_data/fixed_all_xrs_Jun19.csv"), parse_dates=["Timestamp"])
xs = np.log10(x.set_index("Timestamp")["B_AVG"].clip(lower=1e-9)).resample("1h", label="right", closed="right").mean()
xg = cc.g16_hourly()
both = pd.concat([xs.rename("s"), xg.rename("g")], axis=1).loc[O0:O1].dropna()
both = both[both.s > -8.5]
out["xrs_hourly"] = dict(n=int(len(both)), median_abs=float((both.s - both.g).abs().median()),
                         p95_abs=float((both.s - both.g).abs().quantile(0.95)),
                         corr=float(np.corrcoef(both.s, both.g)[0, 1]),
                         median_diff_active=float((both.s - both.g)[both.s > -6].median()))

# ---- 4: full-disk labels
fd = np.load(os.path.join(PROC, "fulldisk_labels.npz"))
hrs = pd.to_datetime(fd["t"], unit="s")
k = (hrs >= O0) & (hrs < O1)
yg = cc.fulldisk_labels(fd["t"][k])
ys = fd["y"][k]
out["fd_labels"] = dict(agree=float((yg == ys).mean()),
                        **{f"agree_ge{l}": float(((yg >= l) == (ys >= l)).mean()) for l in (1, 2, 3)},
                        n_pos_swan={l: int((ys >= l).sum()) for l in (1, 2, 3)},
                        n_pos_g16={l: int((yg >= l).sum()) for l in (1, 2, 3)})

# ---- 5: region attribution vs SWAN per-HARP flare flags
hf = np.load(os.path.join(PROC, "harp_flares.npz"))
sw = pd.DataFrame(dict(harp=hf["harp"], t=pd.to_datetime(hf["t"], unit="s"), c=hf["c"]))
sw = sw[(sw.t >= O0) & (sw.t < O1)]
JJ = pd.read_parquet(cc.JSOC)
JJ = JJ[(JJ.t >= O0 - pd.Timedelta("2D")) & (JJ.t < O1 + pd.Timedelta("2D"))]
res = {}
for rule in ["noaa", "noaa+space", "space"]:
    at = cc.attribute(cc.hek_flares(O0, O1), JJ, rule)
    at = at[at.c >= 1]
    # match SWAN rows (12-min flags, one per flare) to attributed flares: same HARP, |dt| <= 30 min
    tp = 0
    used = set()
    for r in sw.itertuples():
        cand = at[(at.harp == r.harp) & ((at.t - r.t).abs() <= pd.Timedelta("30min"))]
        if len(cand):
            tp += 1
            used.update(cand.index.tolist())
    prec = len(used) / max(len(at), 1)
    rec = tp / max(len(sw), 1)
    # class agreement among matched (>= M)
    res[rule] = dict(n_swan=int(len(sw)), n_attr=int(len(at)), recall=float(rec), precision=float(prec),
                     n_swan_M=int((sw.c >= 2).sum()), n_attr_M=int((at.c >= 2).sum()))
out["attribution"] = res
json.dump(out, open(os.path.join(ROOT, "results", "c25_check.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "features"}, indent=1))
print("features: worst median_abs", max(v["median_abs"] for v in feat.values()),
      "min frac_equal", min(v["frac_equal_1e3"] for v in feat.values()))
