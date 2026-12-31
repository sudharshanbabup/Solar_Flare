"""swpc_parse.py: day-one probabilities of M and X flares from the joint USAF/NOAA Report of
Solar-Geophysical Activity (RSGA), archived by NOAA NCEI. Each report is issued at 2200 UT
on day d and forecasts day d+1 (00-24 UT). Output: data/swpc/swpc_day1.csv (date of the
forecast day, pM, pX in [0, 1], issue time)."""
import glob, os, re, pandas as pd
D = "../data/swpc"
rows = []
for f in sorted(glob.glob(D + "/rsga/*RSGA.txt")):
    d = pd.Timestamp(os.path.basename(f)[:8])
    txt = open(f, errors="ignore").read().upper()
    m = re.search(r"CLASS M\s+(\d+)/(\d+)/(\d+)", txt)
    x = re.search(r"CLASS X\s+(\d+)/(\d+)/(\d+)", txt)
    if m and x:
        rows.append(dict(day=d + pd.Timedelta("1D"), issue=d + pd.Timedelta("22h"),
                         pM=int(m.group(1)) / 100, pX=int(x.group(1)) / 100))
df = pd.DataFrame(rows).drop_duplicates("day").sort_values("day")
df.to_csv(D + "/swpc_day1.csv", index=False)
print(len(df), "forecasts", df.day.min().date(), "to", df.day.max().date())
