"""c23_build.py: full disk stream for the decline of solar cycle 23 (X-ray only).
SHARP data start in 2010, so this test uses an X-ray only score. Data (NOAA NCEI):
  GOES-8/10/12 XRS reprocessed science 1-min averages (true flux; times 0.7 to the
  traditional scale of the flare lists and of the SWAN archive), priority GOES-10, then
  GOES-12, then GOES-8;
  NOAA GOES X-ray flare reports (goes-xrs-report_YYYY.txt): peak time and class.
Issuance every hour; label = largest class peaking in (t, t + 24 h].
Features at t (all known at t): hourly mean and max of log flux over the last 24 h,
24 h max, numbers of C, M and X flares peaking in the last 24 h and 72 h, hours since the
last M flare (capped at 720). Score: one logistic regression per level (>= C, >= M, >= X)
on standardized features, trained on 1996-09 to 2000-12 (rise and first maximum).
Calibration 2001 (second maximum, as 2014 for cycle 24), test 2002 to 2008 (decline and
minimum). Output: ../data/c23/c23_stream.npz"""
import glob, os, numpy as np, pandas as pd, netCDF4 as nc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
D = "../data/c23"
# ---------------------------------------------------------------- 1-min flux
def load(sat):
    T, F = [], []
    for f in sorted(glob.glob(f"{D}/xrs/sci_xrsf-l2-avg1m_{sat}_d*.nc")):
        d = nc.Dataset(f)
        x = np.ma.filled(d["xrsb_flux"][:].astype(float), np.nan)
        fl = np.ma.filled(d["xrsb_flags"][:], 1); x[fl != 0] = np.nan; x[x <= 0] = np.nan
        T.append(np.asarray(d["time"][:], float)); F.append(x); d.close()
    s = pd.Series(np.concatenate(F), index=pd.to_datetime(np.concatenate(T), unit="s").round("min"))
    return s[~s.index.duplicated()].sort_index()
if not os.path.exists(f"{D}/xrsb_1min.parquet"):
    S = {g: load(g) for g in ["g10", "g12", "g08"]}
    idx = pd.date_range("1996-01-01", "2009-12-31 23:59", freq="1min")
    x = pd.Series(np.nan, index=idx)
    for g in ["g10", "g12", "g08"]:
        s = S[g].reindex(idx)
        x = x.fillna(s)
    (x * 0.7).to_frame("xrsb").to_parquet(f"{D}/xrsb_1min.parquet")
x = pd.read_parquet(f"{D}/xrsb_1min.parquet")["xrsb"]
print("1-min coverage", round(x.notna().mean(), 4))
# ---------------------------------------------------------------- flare list
rows = []
for f in sorted(glob.glob(f"{D}/list/goes-xrs-report_*.txt")):
    for ln in open(f, errors="ignore"):
        if len(ln) < 63 or not ln.startswith("31777"):
            continue
        try:
            day = pd.Timestamp("19" + ln[5:11] if int(ln[5:7]) > 50 else "20" + ln[5:11])
            st, pk = ln[13:17], ln[23:27]
            if not pk.strip().isdigit():
                continue
            t = day + pd.Timedelta(hours=int(pk[:2]), minutes=int(pk[2:]))
            if st.strip().isdigit() and int(pk) < int(st):
                t += pd.Timedelta("1D")
            L = ln[59]
            if L in "CMX":
                rows.append((t, " CMX".index(L), {"C": 1e-6, "M": 1e-5, "X": 1e-4}[L] * int(ln[60:63]) / 10))
        except ValueError:
            continue
fl = pd.DataFrame(rows, columns=["t", "c", "flux"]).sort_values("t").drop_duplicates("t")
fl = fl[(fl.t >= "1996-01-01") & (fl.t < "2010-01-02")]
print("flares", fl.c.value_counts().sort_index().to_dict())
# ---------------------------------------------------------------- hourly features and labels
hours = pd.date_range("1996-09-01", "2008-12-31 23:00", freq="1h")
lg = np.log10(x.clip(lower=1e-9))
hm = lg.resample("1h", label="right", closed="right").mean().reindex(hours).ffill(limit=3)
hx = lg.resample("1h", label="right", closed="right").max().reindex(hours).ffill(limit=3)
ok = hm.notna() & hx.notna()
hm, hx = hm.fillna(-8.0).values, hx.fillna(-8.0).values
lagm = np.stack([np.roll(hm, k) for k in range(24)], 1)
lagx = np.stack([np.roll(hx, k) for k in range(24)], 1)
pt = fl.t.values.astype("datetime64[s]").astype(np.int64); pc = fl.c.values
th = hours.values.astype("datetime64[s]").astype(np.int64)
def count(lev, back):
    k = pc >= lev; p = pt[k]
    return np.searchsorted(p, th, side="right") - np.searchsorted(p, th - back * 3600, side="right")
cnt = np.stack([count(l, b) for l in (1, 2, 3) for b in (24, 72)], 1)
pm = pt[pc >= 2]; j = np.searchsorted(pm, th, side="right") - 1
since = np.where(j >= 0, np.minimum((th - pm[np.maximum(j, 0)]) / 3600, 720), 720)
Xf = np.column_stack([lagm, lagx, lagx.max(1), np.log1p(cnt), since / 720])
lo = np.searchsorted(pt, th, side="right"); hi = np.searchsorted(pt, th + 24 * 3600, side="right")
y = np.array([pc[a:b].max() if b > a else 0 for a, b in zip(lo, hi)], np.int8)
valid = ok.values & (np.arange(len(hours)) >= 24)
tr = valid & (hours < "2001-01-01") & (hours < pd.Timestamp("2001-01-01") - pd.Timedelta("24h"))
sc = StandardScaler().fit(Xf[tr])
P = np.zeros((len(hours), 3))
for l in range(3):
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xf[tr]), (y[tr] >= l + 1).astype(int))
    P[:, l] = m.predict_proba(sc.transform(Xf))[:, 1]
np.savez_compressed(f"{D}/c23_stream.npz", t=th, y=y, P=P, valid=valid, fl_t=pt, fl_c=pc)
for nm, (a, b) in {"train": ("1996-09-01", "2001-01-01"), "cal": ("2001-01-01", "2002-01-01"), "test": ("2002-01-01", "2009-01-01")}.items():
    k = valid & (hours >= a) & (hours < b)
    print(nm, int(k.sum()), "hours, positives C/M/X", [int((y[k] >= l).sum()) for l in (1, 2, 3)],
          "flares M+", int(((pc >= 2) & (pt >= pd.Timestamp(a).value // 10**9) & (pt < pd.Timestamp(b).value // 10**9)).sum()))
from sklearn.metrics import roc_auc_score
k = valid & (hours >= "2002-01-01")
print("test AUC C/M/X", [round(roc_auc_score(y[k] >= l + 1, P[k, l]), 3) for l in range(3)])
