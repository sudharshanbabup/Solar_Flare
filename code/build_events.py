"""
build_events.py
Flare events per HARP from the SWAN archive (12-min rows with C/M/X flare flags), used to
group region forecasts by the flare that makes them positive (event weights).
Output: PROC/harp_flares.npz with arrays harp, t (unix s), c (1=C, 2=M, 3=X).
"""
import glob, os, sys
import numpy as np, pandas as pd
RAW = sys.argv[1] if len(sys.argv) > 1 else "../data/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../data/proc"
H, T, C = [], [], []
seen = set()
for f in sorted(glob.glob(os.path.join(RAW, "SWAN/partition*/*.csv"))):
    harp = int(os.path.basename(f)[:-4])
    if harp in seen:                 # same rule as build_dataset.py: keep the first file
        continue
    seen.add(harp)
    d = pd.read_csv(f, sep="\t", usecols=["Timestamp", "CFLARE", "MFLARE", "XFLARE"], parse_dates=["Timestamp"])
    d = d.drop_duplicates("Timestamp")
    lab = np.zeros(len(d), int)
    for k, col in enumerate(["CFLARE", "MFLARE", "XFLARE"]):
        lab = np.where(d[col].fillna(0).values > 0, k + 1, lab)
    k = lab > 0
    H += [harp] * int(k.sum()); C += lab[k].tolist()
    T += (d.Timestamp.values[k].astype("datetime64[s]").astype(np.int64)).tolist()
np.savez_compressed(os.path.join(OUT, "harp_flares.npz"), harp=np.array(H), t=np.array(T), c=np.array(C))
print("flare rows", len(H), "by class", np.bincount(C, minlength=4)[1:])
