"""new_build.py: held out streams of 2025 and 2026, built after the method was frozen. GOES-19 XRS science data, GOES-18 where a GOES-19 day is missing,
on the scale used for 2019 to 2024. X-ray only score with the recipe of c23_build.py: trained on
2017-07 to 2023, calibrated on 2024, tested from 2025-01-01. SWPC probabilities: calibrated on 2024.
Outputs data/new/c25d_stream.npz and the flare list data/new/flares_all.npz."""
import glob, os, re, numpy as np, pandas as pd, netCDF4 as nc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from goes16_time import tconv
import c25_common as cc
D = "../data/new"; SC = cc.G16_SCALE


def pick(prod):
    d = {}
    for f in glob.glob(f"{D}/{prod}/*.nc"):
        g, day = re.search(r"_g(\d\d)_d(\d{8})", os.path.basename(f)).groups()
        if day not in d or g == "19":
            d[day] = f
    return [d[k] for k in sorted(d)]


def load_new():
    T, F, R = [], [], []
    for f in pick("avg1m"):
        try:
            d = nc.Dataset(f)
        except OSError:
            continue
        x = np.ma.filled(d["xrsb_flux"][:].astype(float), np.nan); x[np.ma.filled(d["xrsb_flag"][:], 1) != 0] = np.nan
        T.append(tconv(d["time"][:])); F.append(x); d.close()
    s = pd.Series(np.concatenate(F), index=pd.to_datetime(np.concatenate(T))).sort_index(); s = s[~s.index.duplicated()]
    for f in pick("flsum"):
        try:
            d = nc.Dataset(f)
        except OSError:
            continue
        k = np.array([str(v) == "EVENT_PEAK" for v in d["status"][:]])
        if k.any():
            R += list(zip(tconv(d["time"][:])[k], np.ma.filled(d["xrsb_flux"][:].astype(float), np.nan)[k]))
        d.close()
    return s, pd.DataFrame(R, columns=["t", "f"]).drop_duplicates("t").sort_values("t")


if __name__ == "__main__":
    s, fn = load_new(); last = s.index.max().floor("D"); print("flux", s.index.min(), s.index.max(), "valid share", round(float(s.notna().mean()), 3))
    old = pd.read_parquet("../data/c25/g16_xrsb_1min.parquet")["xrsb"]; x = pd.concat([old[old.index < s.index.min()], s]) * SC
    fo = pd.read_parquet("../data/c25/g16_flares.parquet")[["peak_time", "peak_flux_true"]]; fo.columns = ["t", "f"]
    fl = pd.concat([fo[fo.t < pd.Timestamp("2025-01-01")], fn[fn.t >= pd.Timestamp("2025-01-01")]]); fl["c"] = np.searchsorted([1e-6, 1e-5, 1e-4], fl.f.values * SC * (1 + 1e-9), "right")
    fl = fl[(fl.c > 0) & fl.f.notna()].sort_values("t"); pt = fl.t.values.astype("datetime64[s]").astype(np.int64); pc = fl.c.values
    hours = pd.date_range("2017-07-01", last - pd.Timedelta("1D"), freq="1h"); th = hours.values.astype("datetime64[s]").astype(np.int64)
    lg = np.log10(x.clip(lower=1e-9)); hm = lg.resample("1h", label="right", closed="right").mean().reindex(hours).ffill(limit=3)
    hx = lg.resample("1h", label="right", closed="right").max().reindex(hours).ffill(limit=3); valid = (hm.notna() & hx.notna()).values & (np.arange(len(hours)) >= 72)
    hm, hx = hm.fillna(-8.).values, hx.fillna(-8.).values; cnt = []
    for l in (1, 2, 3):
        p = pt[pc >= l]; cnt += [np.searchsorted(p, th, "right") - np.searchsorted(p, th - b * 3600, "right") for b in (24, 72)]
    pm = pt[pc >= 2]; j = np.searchsorted(pm, th, "right") - 1; since = np.where(j >= 0, np.minimum((th - pm[np.maximum(j, 0)]) / 3600, 720), 720)
    lm = np.stack([np.roll(hm, k) for k in range(24)], 1); lx = np.stack([np.roll(hx, k) for k in range(24)], 1)
    X = np.column_stack([lm, lx, lx.max(1), np.log1p(np.stack(cnt, 1)), since / 720])
    lo, hi = np.searchsorted(pt, th, "right"), np.searchsorted(pt, th + 86400, "right"); y = np.array([pc[a:b].max() if b > a else 0 for a, b in zip(lo, hi)], np.int8)
    tr = valid & (hours < pd.Timestamp("2023-12-31")); sc = StandardScaler().fit(X[tr]); P = np.zeros((len(hours), 3))
    for l in range(3):
        P[:, l] = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr] >= l + 1).predict_proba(sc.transform(X))[:, 1]
    np.savez_compressed(f"{D}/c25d_stream.npz", t=th, y=y, P=P, valid=valid, fl_t=pt, fl_c=pc)
    for nm, a, b in (("train", "2017-07-01", "2024-01-01"), ("cal", "2024-01-01", "2025-01-01"), ("test", "2025-01-01", "2030-01-01")):
        k = valid & (hours >= a) & (hours < b); kk = (hours >= a) & (hours < b)
        print(nm, int(k.sum()), "of", int(kk.sum()), "hours to", hours[kk][-1], "positives", [int((y[k] >= l).sum()) for l in (1, 2, 3)], "M+ flares", int(((pc >= 2) & (pt >= pd.Timestamp(a).timestamp()) & (pt < pd.Timestamp(b).timestamp())).sum()))
    k = valid & (hours >= "2025-01-01"); print("test AUC", [round(roc_auc_score(y[k] >= l, P[k, l - 1]), 3) for l in (1, 2, 3)]); print("M+ flares per year", pd.Series(pc[pc >= 2]).groupby(pd.to_datetime(pt[pc >= 2], unit="s").year).size().to_dict())
