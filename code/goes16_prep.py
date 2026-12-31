"""goes16_prep.py: GOES-16 XRS (science quality, true flux units) 2017-07..2024-12 ->
   hourly log flux and a flare list, both converted to the scale of the SWAN archive."""
import glob, os, numpy as np, pandas as pd, netCDF4 as nc
G = "../data/goes16"; OUT = "../data/c25"; os.makedirs(OUT, exist_ok=True)
EPOCH = np.datetime64("2000-01-01T12:00:00")
def tconv(v): return (EPOCH + (np.asarray(v, float) * 1e6).astype("timedelta64[us]")).astype("datetime64[s]")
# 1-min flux
T, F = [], []
for f in sorted(glob.glob(f"{G}/avg1m/*.nc")):
    d = nc.Dataset(f); x = np.ma.filled(d["xrsb_flux"][:].astype(float), np.nan)
    fl = np.ma.filled(d["xrsb_flag"][:], 1); x[fl != 0] = np.nan
    T.append(tconv(d["time"][:])); F.append(x); d.close()
s = pd.Series(np.concatenate(F), index=pd.to_datetime(np.concatenate(T))).sort_index()
s = s[~s.index.duplicated()]
s.to_frame("xrsb").to_parquet(f"{OUT}/g16_xrsb_1min.parquet")
# flare peaks
rows = []
for f in sorted(glob.glob(f"{G}/flsum/*.nc")):
    d = nc.Dataset(f); st = d["status"][:]; k = np.array([str(x) == "EVENT_PEAK" for x in st])
    if k.any():
        t = tconv(d["time"][:])[k]; p = np.ma.filled(d["xrsb_flux"][:].astype(float), np.nan)[k]
        cl = np.array([str(x) for x in d["flare_class"][:]])[k]
        rows += list(zip(t, p, cl))
    d.close()
fl = pd.DataFrame(rows, columns=["peak_time", "peak_flux_true", "class_true"]).drop_duplicates("peak_time").sort_values("peak_time")
fl.to_parquet(f"{OUT}/g16_flares.parquet")
print("1-min samples", len(s), "flares", len(fl), fl.class_true.str[0].value_counts().to_dict())
