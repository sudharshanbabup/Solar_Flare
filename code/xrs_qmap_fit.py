"""xrs_qmap_fit.py: fits the GOES-16 -> SWAN X-ray channel quantile map (c25_common.xrs_map)
on 1-min log fluxes of 2017-07..2018-12 and reports the hourly agreement before and after."""
import json, os
import numpy as np, pandas as pd
import c25_common as cc
x = pd.read_csv("../data/raw/XRS_data/fixed_all_xrs_Jun19.csv", parse_dates=["Timestamp"])
s = np.log10(x.set_index("Timestamp")["B_AVG"].clip(lower=1e-9))
g = np.log10(cc.g16_minute().clip(lower=1e-9))
cc.fit_xrs_map(s, g)
out = {}
for nm, mp in [("raw", False), ("mapped", True)]:
    hs = s.resample("1h", label="right", closed="right").mean()
    hg = cc.g16_hourly(mapped=mp)
    b = pd.concat([hs.rename("s"), hg.rename("g")], axis=1).loc["2017-07-01":"2018-12-29"].dropna()
    d = (b.s - b.g)
    out[nm] = dict(median_abs=float(d.abs().median()), p95_abs=float(d.abs().quantile(.95)),
                   corr=float(np.corrcoef(b.s, b.g)[0, 1]), median_active=float(d[b.s > -6].median()))
print(out)
r = json.load(open("../results/c25_check.json")); r["xrs_qmap"] = out
json.dump(r, open("../results/c25_check.json", "w"), indent=1)
