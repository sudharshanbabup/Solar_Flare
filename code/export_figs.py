"""
export_figs.py -> matlab/data/*.json (one per panel) and matlab/palette.json
Every value comes from results/ (no hand-entered numbers). Render with
matlab/matlab_fig_1.m (MATLAB, or GNU Octave as a fallback).
"""
import json
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "matlab", "data")
os.makedirs(OUT, exist_ok=True)

PAL = {"DR-ACI": dict(color=[0.000, 0.447, 0.698], marker="o", line="-", proposed=True, label="DR-ACI (ours)"),
       "SC": dict(color=[0.000, 0.620, 0.451], marker="s", line="--", label="Split conformal"),
       "RC": dict(color=[0.482, 0.196, 0.580], marker="d", line="-.", label="Rolling recal."),
       "M-ACI": dict(color=[0.902, 0.624, 0.000], marker="^", line=":", label="Marginal ACI"),
       "Fixed-TSS": dict(color=[0.835, 0.369, 0.000], marker="v", line="--", label="Fixed TSS"),
       "DR-ACI-E": dict(color=[0.337, 0.706, 0.914], marker="p", line="-", proposed=True, label="DR-ACI-E"),
       "DR-ACI rank": dict(color=[0.800, 0.475, 0.655], marker="h", line="--", label="DR-ACI, rank scale"),
       "PID": dict(color=[0.580, 0.400, 0.302], marker=">", line="-.", label="Conformal PID"),
       "DtACI": dict(color=[0.550, 0.550, 0.000], marker="<", line=":", label="DtACI"),
       "Oracle": dict(color=[0.35, 0.35, 0.35], marker="none", line=":", label="Hindsight oracle"),
       "Envelope": dict(color=[0.35, 0.35, 0.35], marker="none", line=":", label="Best fixed, hindsight")}
json.dump(PAL, open(os.path.join(ROOT, "matlab", "palette.json"), "w"), indent=1)
# paper name -> key in series_seed0.npz
KEY = {"DR-ACI": "DRACI", "DR-ACI rank": "DRACIrank", "SC": "SC", "RC": "RC", "M-ACI": "MACI", "Fixed-TSS": "FixedTSS",
       "DR-ACI-E": "DRACIE", "PID": "PIDrank", "DtACI": "DtACI"}
CODE = {m: m.replace(" rank", "-rank") for m in KEY}
CODE["PID"] = "PID-rank"          # the better scale for PID on the main streams; log odds for cycle 23 and SWPC


def ser(m, x, y, **kw):
    d = dict(PAL[m])
    d.update(x=[float(v) for v in x], y=[None if v is None else float(v) for v in y])
    d.update(kw)
    return d


def write(name, panel):
    panel["name"] = name
    json.dump(panel, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


SER = [np.load(os.path.join(RES, "series_seed0.npz"))]   # deployed hybrid run
QS = pd.date_range("2015-03-31", "2018-12-31", freq="QE")


def cum_quarterly(S, stream, level, method, event=False):
    """Cumulative miss rate (or event-averaged miss rate) at each quarter end."""
    t = S[f"{stream}_t"]; c = S[f"{stream}_c"]; A = S[f"{stream}_{KEY[method]}_A"]
    pos = np.nonzero(c >= level)[0]
    pos = pos[np.argsort(t[pos], kind="stable")]
    miss = (A[pos] < level).astype(float)
    w = S[f"{stream}_W"][pos, level - 1] if event else np.ones(len(pos))
    cm = np.cumsum(w * miss) / np.cumsum(w)
    when = pd.to_datetime(np.round(t[pos] * 3600).astype(np.int64), unit="s").values
    xs, ys = [], []
    for q in QS:
        k = np.searchsorted(when, q.to_datetime64(), side="right") - 1
        if k >= 0:
            xs.append(q.year + q.dayofyear / 365.25); ys.append(cm[k])
    return np.array(xs), np.array(ys)


def seed_mean(fn, *a, **kw):
    r = [fn(S, *a, **kw) for S in SER]
    return r[0][0], np.mean([x[1] for x in r], 0)


YEARS = list(range(2015, 2025))
YR = dict(xlim=[2014.6, 2025.1], xticks=[2015, 2017, 2019, 2021, 2023], xticklabels=["2015", "2017", "2019", "2021", "2023"])


def yearly(S, stream, level, method, event=False):
    """Miss rate (or per-flare miss rate) of positives issued in each calendar year."""
    t = S[f"{stream}_t"]; c = S[f"{stream}_c"]; A = S[f"{stream}_{KEY[method]}_A"]
    yr = pd.to_datetime(np.round(t * 3600).astype(np.int64), unit="s").year.values
    pos = c >= level
    w = S[f"{stream}_W"][:, level - 1] if event else np.ones(len(t))
    miss = pos & (A < level)
    ys = [np.sum((w * miss)[yr == Y]) / max(np.sum((w * pos)[yr == Y]), 1e-12) for Y in YEARS]
    return np.array(YEARS, float), np.array(ys)


SPLIT = [{"kind": "vline", "x": 2018.5, "line": ":", "color": [0.35, 0.35, 0.35]}]
BLUE = PAL["DR-ACI"]["color"]


def val_at(series, key, x):
    """value of the plotted curve `key` at x (must be a plotted point: no interpolation)"""
    s_ = [q for q in series if q.get("id") == key][0]
    i = int(np.argmin(np.abs(np.array(s_["x"], float) - x)))
    assert abs(s_["x"][i] - x) < 1e-9 * max(1.0, abs(x)), (key, x)
    return float(s_["y"][i])


def sid(m, x, y, **kw):
    """series with an id (used by the gain marks of matlab_fig_1)"""
    return ser(m, x, y, id=m, **kw)


# ---- Fig. 2a: region stream, C level, per-forecast miss rate per year
sers = [sid(m, *seed_mean(yearly, "AR", 1, m)) for m in ["Fixed-TSS", "SC", "RC", "DR-ACI"]]
sers.append({"kind": "hline", "y": 0.1, "line": ":"})          # target (named in the caption)
write("fig2a_year_AR_C", dict(layout="trio", xlabel="Year", ylabel="Miss  rate  in  year", ylim=[0, 1.15],
                              series=sers + SPLIT, legend="northeast", lock_ylim=True,
                              gains=[{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": 2016, "text": " "},
                                     {"type": "callout", "point": [2016.02, val_at(sers, "SC", 2016) + 0.035], "text_at": [2016.08, 0.5],
                                      "text": "%.2f" % (val_at(sers, "DR-ACI", 2016) - val_at(sers, "SC", 2016)),
                                      "color": BLUE, "bold": True}], **YR))
# ---- Fig. 2b: full disk, M level, per-flare miss rate per year
sers = [sid(m, *seed_mean(yearly, "FD", 2, m, event=True)) for m in ["Fixed-TSS", "SC", "RC", "DR-ACI-E"]]
for s_ in sers:                      # 2018 and 2019 have no M flare: break the lines there
    s_["y"] = [None if x in (2018.0, 2019.0) else y for x, y in zip(s_["x"], s_["y"])]
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
d22 = val_at(sers, "Fixed-TSS", 2022) - val_at(sers, "DR-ACI-E", 2022)
write("fig2b_year_FD_M_event", dict(layout="trio", xlabel="Year", ylabel="Miss  rate  per  flare  in  year", ylim=[0, 1.95], yticks=[0, 0.5, 1, 1.5],
                                    series=sers + SPLIT, legend="northeast", lock_ylim=True,
                                    gains=[{"type": "ygap", "from": "DR-ACI-E", "to": "Fixed-TSS", "at": 2022, "text": " "},
                                           {"type": "callout", "point": [2022, val_at(sers, "Fixed-TSS", 2022) + 0.03], "text_at": [2022.45, 0.78],
                                            "text": "%.2f" % (-d22), "color": PAL["DR-ACI-E"]["color"], "bold": True}],
                                    **YR))
# ---- Fig. 2c: full disk M false alarm rate per year on the two score scales
S0 = SER[0]


def far_year(m):
    t = S0["FD_t"]; c = S0["FD_c"]; A = S0[f"FD_{KEY[m]}_A"]
    yr = pd.to_datetime(np.round(t * 3600).astype(np.int64), unit="s").year.values
    return [float(((A >= 2) & (c < 2) & (yr == Y)).sum() / max(((c < 2) & (yr == Y)).sum(), 1)) for Y in YEARS]


sers = [sid(m, YEARS, far_year(m)) for m in ["SC", "DR-ACI rank", "DR-ACI"]]
g = {Y: val_at(sers, "DR-ACI", Y) - val_at(sers, "DR-ACI rank", Y) for Y in YEARS}
yb = 2020 if 2020 in g else min(g, key=g.get)
write("fig2c_far_FD_M", dict(layout="trio", xlabel="Year", ylabel="False  alarm  rate  in  year", ylim=[0, 1.75], yticks=[0, 0.5, 1, 1.5],
                             series=sers + SPLIT, legend="northeast", lock_ylim=True,
                             gains=[{"type": "ygap", "from": "DR-ACI", "to": "DR-ACI rank", "at": yb, "text": " "},
                                    {"type": "callout", "point": [yb + 0.03, 0.5 * (val_at(sers, "DR-ACI", yb) + val_at(sers, "DR-ACI rank", yb))],
                                     "text_at": [yb + 0.12, 0.88], "text": "%.2f" % g[yb], "color": BLUE, "bold": True}], **YR))

# ---- Fig. 3a: worst miss rate over any block of K consecutive revealed positives (Theorem 2)
WIN = json.load(open(os.path.join(RES, "windows.json")))["AR-C"]
Kw = np.array(WIN["K"]); ND = WIN["n_decline"]
pick = [133, 276, 574, 1194, 2482, 5162, ND, 22325, 46428]          # roughly log-spaced, plus the decline
sel = np.unique([int(np.argmin(np.abs(Kw - k))) for k in pick])
sers = [sid(m, Kw[sel], np.array(WIN[KEY[m]])[sel]) for m in ["SC", "PID", "DtACI", "DR-ACI"]]
kb = Kw >= 1000
sers.append({"kind": "ref", "x": Kw[kb].tolist(), "y": np.minimum(np.array(WIN["bound"])[kb], 1.0).tolist(),
             "color": [0.35, 0.35, 0.35], "line": "--", "label": ""})
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
ratio = val_at(sers, "SC", ND) / val_at(sers, "DR-ACI", ND)
write("fig3a_block_AR_C", {"layout": "quad", "xlabel": "Block length {\\itK} (positives)", "ylabel": "Worst  block  miss  rate",
                           "xscale": "log", "yscale": "log", "xlim": [100, 70000], "ylim": [0.004, 1.4], "legend": "southwest", "lock_ylim": True,
                           "xticks": [100, 1000, 10000], "xticklabels": ["10^2", "10^3", "10^4"],
                           "yticks": [0.1, 0.2, 0.5, 1], "yticklabels": ["0.1", "0.2", "0.5", "1"], "series": sers,
                           "gains": [{"type": "ygap", "from": "SC", "to": "DR-ACI", "at": ND, "text": " ", "color": BLUE},
                                     {"type": "callout", "point": [ND * 1.04, val_at(sers, "SC", ND) * 1.12], "text_at": [15000, 0.62],
                                      "text": "%.1f\\times" % ratio, "color": BLUE, "bold": True}]})

# ---- Fig. 3b: adaptive adversary, worst prefix excess vs Q
ad = json.load(open(os.path.join(RES, "adversary.json")))
Ps = sorted(set(r["P"] for r in ad))
Qv = [float(np.mean([r["Q"] for r in ad if r["P"] == P])) for P in Ps]
ex = [float(np.max([r["excessK"] for r in ad if r["P"] == P])) for P in Ps]
up = [[r for r in ad if r["P"] == P][0]["upper"] for P in Ps]
lo = [max([r for r in ad if r["P"] == P][0]["lower"], 0) for P in Ps]
write("fig3b_adversary", {"layout": "quad", "xlabel": "In flight positives {\\itQ}", "ylabel": "Worst excess misses",
                          "xlim": [0, 66], "ylim": [0, 70],
                          "series": [{"label": "Adaptive adversary", "x": Qv, "y": ex, "color": PAL["DR-ACI"]["color"], "marker": "o", "line": "-", "proposed": True},
                                     {"label": "Upper bound, Thm. 1", "x": Qv, "y": up, "color": [0.35, 0.35, 0.35], "marker": "none", "line": "--"},
                                     {"label": "Lower bound, Prop. 1", "x": Qv, "y": lo, "color": [0.35, 0.35, 0.35], "marker": "none", "line": ":"}]})

# ---- Fig. 4: target sweep and trade-off frontier
al = json.load(open(os.path.join(RES, "stream_alpha.json")))
alphas = sorted(al, key=float); A_ = [float(a) for a in alphas]
fr = json.load(open(os.path.join(RES, "frontier.json")))


def oracle(key, metric, grid):
    vals = []
    for rows in fr[key]:
        x = np.array([r[metric] for r in rows]); y = np.array([r["far"] for r in rows])
        o = np.argsort(x); vals.append(np.interp(grid, x[o], y[o]))
    return np.mean(vals, 0)


ALR = json.load(open(os.path.join(RES, "stream_alpha.json")))
# ---- Fig. 3c: achieved against requested miss rate in the decline (region C)
ph = "decline 2015-18"
s1 = [sid(m, A_, [ALR[a][0]["AR"][CODE[m]]["C"]["phases"][ph]["fnr"] for a in alphas]) for m in ["SC", "RC", "PID", "DtACI", "DR-ACI"]]
for s_ in s1:
    s_["x"] = s_["x"][::2] + [] ; s_["y"] = s_["y"][::2]      # every second target keeps markers apart
s1.append({"kind": "ref", "x": [0.03, 0.34], "y": [0.03, 0.34]})
write("fig3c_target_AR_C_decline", {"layout": "quad", "xlabel": "Target \\alpha", "ylabel": "Miss  rate,  2015  to  2018",
                                    "xlim": [0.03, 0.34], "ylim": [0, 1.12], "yticks": [0, 0.2, 0.4, 0.6, 0.8, 1.0], "xticks": [0.1, 0.2, 0.3], "legend": "northwest", "lock_ylim": True,
                                    "series": s1, 
                                    "gains": [{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": 0.2, "text": " "},
                                              {"type": "callout", "point": [0.201, val_at(s1, "DR-ACI", 0.2) - 0.02], "text_at": [0.21, 0.06],
                                               "text": "%.2f" % (val_at(s1, "DR-ACI", 0.2) - val_at(s1, "SC", 0.2)),
                                               "color": BLUE, "bold": True}]})
# ---- Fig. 3d: false alarms against miss rate over the decade (region C), with the hindsight oracle
key, metric = "AR-C", "fnr"
s2 = [sid(m, [ALR[a][0]["AR"][CODE[m]]["C"]["fnr"] for a in alphas][::2], [ALR[a][0]["AR"][CODE[m]]["C"]["far"] for a in alphas][::2])
      for m in ["SC", "PID", "DR-ACI"]]
g = np.linspace(0.04, 0.33, 40)
s2.append(ser("Oracle", g, oracle(key, "mr", g), id="Oracle"))
x10, y10 = ALR["0.1"][0]["AR"][CODE["DR-ACI"]]["C"]["fnr"], ALR["0.1"][0]["AR"][CODE["DR-ACI"]]["C"]["far"]   # operating point at alpha = 0.1
write("fig3d_tradeoff_AR_C", {"layout": "quad", "xlabel": "Miss rate,  2015  to  2024", "ylabel": "False alarm rate",
                              "xlim": [0.03, 0.33], "ylim": [0, 1.9], "yticks": [0, 0.4, 0.8, 1.2, 1.6], "xticks": [0.1, 0.2, 0.3], "legend": "northeast", "lock_ylim": True,
                              "series": s2, 
                              "gains": [{"type": "ygap", "from": "DR-ACI", "to": "Oracle", "at": x10, "text": " "},
                                        {"type": "callout", "point": [x10 + 0.004, y10 + 0.008], "text_at": [0.165, 0.29],
                                         "text": "+%.3f" % (y10 - float(oracle(key, "mr", np.array([x10]))[0])),
                                         "color": BLUE, "bold": True}]})

CODE["PID"] = "PID"
# ---- Fig. 4a: cycle 23 decline, full disk M, miss rate per year (X-ray only score)
C23 = json.load(open(os.path.join(RES, "stream_c23.json")))
Y23 = list(range(2002, 2008))      # 2008 has 24 positive hours only
YR23 = dict(xlim=[2001.6, 2007.4], xticks=[2002, 2003, 2004, 2005, 2006, 2007], xticklabels=["2002", "", "2004", "", "2006", ""])
YR23b = dict(xlim=[2001.8, 2009.1], xticks=[2002, 2004, 2006, 2008], xticklabels=["2002", "2004", "2006", "2008"])
sers = []
for m in ["Fixed-TSS", "SC", "PID", "DtACI", "DR-ACI"]:
    y = [C23[CODE[m]]["M"]["yearly"][str(Y)]["mr"] for Y in Y23]
    sers.append(sid(m, Y23, y, label=PAL[m]["label"] + ", FAR %.2f" % C23[CODE[m]]["M"]["far"]))
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
write("fig4a_c23_year", dict(layout="trio", xlabel="Year", ylabel="Miss  rate  in  year", ylim=[0, 1.45], series=sers, legend="northwest", lock_ylim=True,
                             gains=[{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": 2005, "text": " "},
                                    {"type": "callout", "point": [2005.03, val_at(sers, "SC", 2005) + 0.03], "text_at": [2004.0, 0.6],
                                     "text": "%.2f" % (val_at(sers, "DR-ACI", 2005) - val_at(sers, "SC", 2005)), "color": BLUE, "bold": True}], **YR23))
# ---- Fig. 3d (quad version of 4a for the paper): cycle 23 per year, FAR in the legend
sers = []
SHORT = {"Fixed-TSS": "Fixed TSS", "SC": "Split conf.", "PID": "Conf. PID", "DtACI": "DtACI", "DR-ACI": "DR-ACI (ours)"}
for m in ["Fixed-TSS", "SC", "PID", "DtACI", "DR-ACI"]:
    y = [C23[CODE[m]]["M"]["yearly"][str(Y)]["mr"] for Y in Y23]
    sers.append(sid(m, Y23, y, label="%s, %.2f" % (SHORT[m], C23[CODE[m]]["M"]["far"])))
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
write("fig4a_c23_q", dict(layout="quad", xlabel="Year", ylabel="Miss  rate  in  year", ylim=[0, 1.75], yticks=[0, 0.4, 0.8, 1.2, 1.6], series=sers,
                          legend="northwest", lock_ylim=True,
                          gains=[{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": 2005, "text": " "},
                                 {"type": "callout", "point": [2005.03, val_at(sers, "SC", 2005) + 0.03], "text_at": [2005.75, 0.43],
                                  "text": "%.2f" % (val_at(sers, "DR-ACI", 2005) - val_at(sers, "SC", 2005)), "color": BLUE, "bold": True}],
                          xlim=[2001.6, 2007.4], xticks=[2002, 2004, 2006], xticklabels=["2002", "2004", "2006"]))
# ---- Fig. 3d of the paper: cycle 22 decline, full disk M, FAR in the legend
C22 = json.load(open(os.path.join(RES, "stream_c22.json"))); Y22 = [Y for Y in range(1992, 1997) if C22["SC"]["M"]["yearly"][str(Y)]["mr"] is not None]
sers = [sid(m, Y22, [C22[CODE[m]]["M"]["yearly"][str(Y)]["mr"] for Y in Y22], label="%s, %.2f" % (SHORT[m], C22[CODE[m]]["M"]["far"]))
        for m in ["Fixed-TSS", "SC", "PID", "DtACI", "DR-ACI"]]
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
g = val_at(sers, "DR-ACI", 1993) - val_at(sers, "SC", 1993)
write("fig4a_c22_q", dict(layout="quad", xlabel="Year", ylabel="Miss  rate  in  year", ylim=[0, 2.7], yticks=[0, 0.5, 1, 1.5, 2, 2.5], series=sers,
                          legend="northwest", lock_ylim=True,
                          gains=[{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": 1993, "text": " "},
                                 {"type": "callout", "point": [1993.03, 0.5 * (val_at(sers, "SC", 1993) + val_at(sers, "DR-ACI", 1993))], "text_at": [1994.35, 0.66],
                                  "text": "%.2f" % g, "color": BLUE, "bold": True}],
                          xlim=[1991.6, 1996.4], xticks=[1992, 1994, 1996], xticklabels=["1992", "1994", "1996"]))
# ---- Fig. 4b: SWPC day-one M probabilities, decline of cycle 23, cumulative miss rate
import ext_load
SWS = ext_load.swpc_series()
sers = []
SW = json.load(open(os.path.join(RES, "stream_swpc.json")))["2002-2008"]
for m in ["Fixed-TSS", "SC", "PID", "DtACI", "DR-ACI"]:
    x, y = SWS[CODE[m]]
    sers.append(sid(m, x, y, label=PAL[m]["label"] + ", FAR %.2f" % SW[CODE[m]]["M"]["far"]))
sers.append({"kind": "hline", "y": 0.1, "line": ":"})
xe = [q for q in sers if q.get("id") == "DR-ACI"][0]["x"][-1]
write("fig4b_swpc_cum", dict(layout="trio", xlabel="Year", ylabel="Cumulative  miss  rate", ylim=[0, 1.45], series=sers,
                             legend="northeast", lock_ylim=True,
                             gains=[{"type": "ygap", "from": "DR-ACI", "to": "SC", "at": xe, "text": " "},
                                    {"type": "callout", "point": [xe - 0.05, val_at(sers, "SC", xe) + 0.02], "text_at": [2007.2, 0.36],
                                     "text": "%.2f" % (val_at(sers, "DR-ACI", xe) - val_at(sers, "SC", xe)), "color": BLUE, "bold": True}], **YR23b))
# ---- Fig. 4c: cost-loss value, full disk M, decade
V = json.load(open(os.path.join(RES, "value.json"))); rr = np.array(V["r"]); vf = V["FD-M"]
keep = (rr >= 0.02) & (rr <= 0.5)
sers = [sid(m, rr[keep][::2], np.array(vf[KEY[m]])[keep][::2]) for m in ["SC", "PID", "DtACI", "DR-ACI-E"]]
sers.append(ser("Envelope", rr[keep], np.array(vf["Envelope"])[keep], id="Envelope"))
sers.append({"kind": "hline", "y": 0.0, "line": "-", "color": [0.6, 0.6, 0.6]})
write("fig4c_value_FD_M", dict(layout="trio", xlabel="Cost  ratio  {\\itC}/{\\itL}", ylabel="Relative  value", xscale="log",
                               xlim=[0.018, 0.55], ylim=[-2.6, 1.0], legend="southwest", lock_ylim=True, xticks=[0.02, 0.05, 0.1, 0.2, 0.5],
                               xticklabels=["0.02", "0.05", "0.1", "0.2", "0.5"], series=sers))
print("wrote", sorted(os.listdir(OUT)))
