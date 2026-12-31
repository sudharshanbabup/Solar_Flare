"""
jsoc_load.py
Reads the JSOC hmi.sharp_cea_720s keyword dumps (hourly, 2017-07..2024-12; fetched with
data_download/dl_jsoc.sh) into one table:
  ../data/c25/jsoc_sharp.parquet
Columns: t (UTC, hour), HARPNUM, NOAA_ARS (str), 24 SHARP keywords, HC_ANGLE, QUALITY.
HC_ANGLE is the heliocentric angle of the flux-weighted centre:
  cos(HC) = sin(B0) sin(lat) + cos(B0) cos(lat) cos(lon),  B0 = CRLT_OBS.
T_REC is TAI; TAI-UTC = 37 s during 2017-2024, so T_REC hours map to UTC hours
(we keep the hour label, as the SWAN archive does).
"""
import glob
import gzip
import json
import os
import sys
import numpy as np
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "../data/jsoc"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../data/c25/jsoc_sharp.parquet"
SHARP = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX",
         "TOTFZ", "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT",
         "MEANGBZ", "MEANGBH", "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX",
         "EPSY", "EPSX", "R_VALUE"]

frames = []
for f in sorted(glob.glob(os.path.join(SRC, "sharp_*.json.gz"))):
    d = json.load(gzip.open(f))
    cols = {k["name"]: k["values"] for k in d["keywords"]}
    df = pd.DataFrame(cols)
    frames.append(df)
df = pd.concat(frames, ignore_index=True)
df["t"] = pd.to_datetime(df["T_REC"].str.replace("_TAI", ""), format="%Y.%m.%d_%H:%M:%S")
df["HARPNUM"] = df["HARPNUM"].astype(int)
num = SHARP + ["LAT_FWT", "LON_FWT", "CRLT_OBS"]
for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["QUALITY"] = df["QUALITY"].apply(lambda s: int(s, 16) if isinstance(s, str) and s.startswith("0x") else -1)
lat, lon, b0 = (np.deg2rad(df[c].values) for c in ["LAT_FWT", "LON_FWT", "CRLT_OBS"])
cos_hc = np.sin(b0) * np.sin(lat) + np.cos(b0) * np.cos(lat) * np.cos(lon)
df["HC_ANGLE"] = np.rad2deg(np.arccos(np.clip(cos_hc, -1, 1)))
df = df.drop_duplicates(["HARPNUM", "t"]).sort_values(["HARPNUM", "t"])
keep = ["t", "HARPNUM", "NOAA_ARS"] + SHARP + ["HC_ANGLE", "LAT_FWT", "LON_FWT", "QUALITY"]
df[keep].reset_index(drop=True).to_parquet(OUT)
print(len(df), "records,", df.HARPNUM.nunique(), "HARPs,", df.t.min(), "to", df.t.max())
