"""c2122_build.py: full disk streams for the declines of solar cycles 21 and 22.
Cycle 22 (development): the recipe of c23_build.py on the
GOES-7/6 XRS 1 min averages of NCEI (legacy data carry the traditional scale, so no factor 0.7) and
the NOAA flare list. Train 1986-09 to 1990, calibrate 1991, test 1992 to 1996-08.
Cycle 21 (development): no 1 min flux before 1986, so the score uses the flare list alone
(counts over 24 and 72 h, hours since the last M flare). Train 1977 to 1980, calibrate 1981,
test 1982 to 1986-08. Output: ../data/old/c21_stream.npz, c22_stream.npz"""
import glob, io, os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
D = "../data/old"


def flares():
    rows = []
    for f in sorted(glob.glob(f"{D}/list/goes-xrs-report_*.txt")):
        for ln in open(f, errors="ignore"):
            if len(ln) < 62 or not ln.startswith("31777") or ln[59] not in "CMX":
                continue
            try:
                day = pd.Timestamp("19" + ln[5:11]); a, pk = ln[13:17].strip(), ln[23:27].strip()
                pk = pk if pk.isdigit() else a                    # peak missing: start time
                t = day + pd.Timedelta(hours=int(pk[:-2] or 0), minutes=int(pk[-2:]))
                if a.isdigit() and int(pk) < int(a):
                    t += pd.Timedelta("1D")
                rows.append((t, " CMX".index(ln[59])))
            except ValueError:
                continue
    return pd.DataFrame(rows, columns=["t", "c"]).sort_values("t").drop_duplicates("t")


def flux():
    p = f"{D}/xrsb_1min.parquet"
    if not os.path.exists(p):
        idx = pd.date_range("1986-01-01", "1996-12-31 23:59", freq="1min"); x = pd.Series(np.nan, index=idx)
        for g in ["g07", "g06", "g08", "g05"]:
            S = []
            for f in sorted(glob.glob(f"{D}/xrs/{g}_xrs_1m_*.csv")):
                txt = open(f, errors="ignore").read(); d = pd.read_csv(io.StringIO(txt[txt.index("data:") + 5:].lstrip()), usecols=["time_tag", "xl"])
                v = pd.to_numeric(d.xl, errors="coerce").to_numpy(float).copy(); v[(v <= 1e-10)] = np.nan
                S.append(pd.Series(v, index=pd.to_datetime(d.time_tag, errors="coerce")))
            s = pd.concat(S); s = s[s.index.notna()]; s = s[~s.index.duplicated()].sort_index()
            x = x.fillna(s.reindex(idx))
        x.to_frame("xrsb").to_parquet(p)
    return pd.read_parquet(p)["xrsb"]


def build(name, start, train_end, cal_end, stop, use_flux):
    fl = flares(); hours = pd.date_range(start, stop, freq="1h", inclusive="left")
    th = hours.values.astype("datetime64[s]").astype(np.int64); pt = fl.t.values.astype("datetime64[s]").astype(np.int64); pc = fl.c.values
    cnt = []
    for l in (1, 2, 3):
        p = pt[pc >= l]
        cnt += [np.searchsorted(p, th, "right") - np.searchsorted(p, th - b * 3600, "right") for b in (24, 72)]
    pm = pt[pc >= 2]; j = np.searchsorted(pm, th, "right") - 1
    since = np.where(j >= 0, np.minimum((th - pm[np.maximum(j, 0)]) / 3600, 720), 720)
    X = [np.log1p(np.stack(cnt, 1)), since / 720]; valid = np.arange(len(hours)) >= 72
    if use_flux:
        lg = np.log10(flux().clip(lower=1e-9))
        hm = lg.resample("1h", label="right", closed="right").mean().reindex(hours).ffill(limit=3)
        hx = lg.resample("1h", label="right", closed="right").max().reindex(hours).ffill(limit=3)
        valid &= (hm.notna() & hx.notna()).values
        hm, hx = hm.fillna(-8.0).values, hx.fillna(-8.0).values
        lm = np.stack([np.roll(hm, k) for k in range(24)], 1); lx = np.stack([np.roll(hx, k) for k in range(24)], 1)
        X = [lm, lx, lx.max(1)] + X
    X = np.column_stack(X)
    lo, hi = np.searchsorted(pt, th, "right"), np.searchsorted(pt, th + 86400, "right")
    y = np.array([pc[a:b].max() if b > a else 0 for a, b in zip(lo, hi)], np.int8)
    tr = valid & (hours < pd.Timestamp(train_end) - pd.Timedelta("24h")); sc = StandardScaler().fit(X[tr]); P = np.zeros((len(hours), 3))
    for l in range(3):
        P[:, l] = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr] >= l + 1).predict_proba(sc.transform(X))[:, 1]
    np.savez_compressed(f"{D}/{name}_stream.npz", t=th, y=y, P=P, valid=valid, fl_t=pt, fl_c=pc)
    for nm, a, b in (("train", start, train_end), ("cal", train_end, cal_end), ("test", cal_end, stop)):
        k = valid & (hours >= a) & (hours < b); s = lambda v: pd.Timestamp(v).timestamp()
        print(name, nm, int(k.sum()), "of", int(((hours >= a) & (hours < b)).sum()), "hours, positives C/M/X", [int((y[k] >= l).sum()) for l in (1, 2, 3)],
              "M+ flares", int(((pc >= 2) & (pt >= s(a)) & (pt < s(b))).sum()))
    k = valid & (hours >= cal_end); print(name, "test AUC C/M/X", [round(roc_auc_score(y[k] >= l + 1, P[k, l]), 3) for l in range(3)])


if __name__ == "__main__":
    build("c21", "1977-01-01", "1981-01-01", "1982-01-01", "1986-09-01", False)
    build("c22", "1986-09-01", "1991-01-01", "1992-01-01", "1996-09-01", True)
