"""make_tables.py: writes the LaTeX bodies of the tables from results/*.json, so that no
table entry is typed by hand. Output: results/tables/."""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); PAP = os.path.join(RES, "tables"); os.makedirs(PAP, exist_ok=True)
M = json.load(open(os.path.join(RES, "stream_main.json")))[0]
f3 = lambda v: ("%.3f" % v)[1:] if v < 1 else "%.3f" % v
DEC, RISE = "decline 2015-18", "rise 2019-24"
ROWS = [("Fixed TSS", "Fixed-TSS"), ("SC", "SC"), ("RC", "RC"), ("M-ACI", "M-ACI"), ("PID", "PID"), ("DtACI", "DtACI"),
        None, ("DR-ACI", "DR-ACI"), ("DR-ACI-E", "DR-ACI-E"), None,
        ("DR-ACI, rank", "DR-ACI-rank")]


def g(stream, m, lev):
    if m == "PID":  # the scale with fewer false alarms, per stream and level, as stated in the paper
        return min((M[stream][k][lev] for k in ("PID", "PID-rank")), key=lambda x: x["far"])
    return M[stream][m][lev]


lines = []
for row in ROWS:
    if row is None:
        lines.append("\\midrule"); continue
    name, m = row
    c, mm, fd, fx = g("AR", m, "C"), g("AR", m, "M"), g("FD", m, "M"), g("FD", m, "X")
    pc, pf = c["phases"], fd["phases"]
    ev = m.startswith("DR-ACI-E")
    cmr = (f"{f3(c['fnr'])} [{f3(c['ev_fnr'])}]" if ev else
           f"{f3(c['fnr'])} ({f3(pc[DEC]['fnr'])}/{f3(pc[RISE]['fnr'])})")
    mmr = f"{f3(mm['fnr'])} [{f3(mm['ev_fnr'])}]" if ev else f3(mm["fnr"])
    lines.append(" & ".join([name, cmr, f3(c["far"]), f"{mmr}/{f3(mm['far'])}", f3(fd["fnr"]),
                             f"{f3(fd['ev_fnr'])} ({f3(pf[DEC]['ev_fnr'])}/{f3(pf[RISE]['ev_fnr'])})",
                             f3(fd["ev_detect"]), f"{f3(fd['far'])} ({f3(pf[DEC]['far'])}/{f3(pf[RISE]['far'])})",
                             f"{f3(fx['fnr'])}/{f3(fx['far'])}"]) + "\\\\")
open(os.path.join(PAP, "tab_main.tex"), "w").write("\n".join(lines) + "\n")
c = g("AR", "SC", "C"); mm = g("AR", "SC", "M"); fd = g("FD", "SC", "M"); fx = g("FD", "SC", "X")
hdr = dict(nC=c["n_pos"], evC=c["n_events"], nM=mm["n_pos"], nFD=fd["n_pos"], evFD=fd["n_events"], nX=fx["n_pos"], evX=fx["n_events"])
hdr["bounds"] = {m: {k: g(*k.split("-")[:1], m, k.split("-")[1])["bound"] for k in ["AR-C", "AR-M", "FD-M", "FD-X"]}
                 for m in ["DR-ACI", "DR-ACI-E", "DR-ACI-nopool", "DR-ACI-E-nopool"]}
hdr["X"] = {m: {ph: {q: (g("FD", m, "X") if ph == "all" else g("FD", m, "X")["phases"][ph]).get(q) for q in
                     ["n_pos", "fnr", "ev_fnr", "far", "wmr", "wmr_lower", "bound", "block_bound", "Kw", "ev_detect"]}
                for ph in ["all", DEC, RISE]} for m in ["SC", "Fixed-TSS", "DR-ACI", "DR-ACI-E", "DR-ACI-nopool", "DR-ACI-E-nopool"]}
BS = json.load(open(os.path.join(RES, "bootstrap.json")))
hdr["boot"] = {k: BS[k]["phases"][DEC]["mr"] for k in ["AR-C-DRACI", "AR-C-SC"]}
json.dump(hdr, open(os.path.join(PAP, "tab_main_meta.json"), "w"), indent=1)
# further streams: cycle 23 and SWPC
C23 = json.load(open(os.path.join(RES, "stream_c23.json"))); C22 = json.load(open(os.path.join(RES, "stream_c22.json"))); SW = json.load(open(os.path.join(RES, "stream_swpc.json"))); NW = json.load(open(os.path.join(RES, "stream_new.json")))
ER = [("Fixed TSS", "Fixed-TSS"), ("SC", "SC"), ("RC", "RC"), ("M-ACI", "M-ACI"), ("PID", "PID"), ("DtACI", "DtACI"),
      None, ("DR-ACI", "DR-ACI"), ("DR-ACI, rank", "DR-ACI-rank"), None, ("Hindsight", "oracle")]
E = []
for row in ER:
    if row is None:
        E.append("\\midrule"); continue
    n, m = row
    q = [(min(d["PID"][lv], d["PID-rank"][lv], key=lambda x: x["far"]) if m == "PID" else d[m][lv]) for d, lv in [(C22, "M"), (C23, "M"), (SW["2015-2024"], "M"), (NW["disk"], "M"), (NW["swpc"], "M")]]
    E.append(n + " & " + " & ".join(f"{f3(x['mr'])}/{f3(x['far'])}" for x in q) + "\\\\")
open(os.path.join(PAP, "tab_ext.tex"), "w").write("\n".join(E) + "\n")
keep = ["mr", "ev_mr", "far", "detect", "bound", "wmr", "wmr_lower", "n_pos", "n_events"]
meta = {"c23": {m: {lv: {k: C23[m][lv][k] for k in keep} for lv in "MX"} for m in ["SC", "DR-ACI", "DR-ACI-E", "DR-ACI-nopool", "DR-ACI-E-nopool", "DR-ACI-frozen", "DR-ACI-E-frozen"]},
        "sw": {t: {m: {k: SW[t][m]["M"][k] for k in keep} for m in ["DR-ACI", "DR-ACI-frozen"]} for t in SW}}
json.dump(meta, open(os.path.join(PAP, "tab_ext_meta.json"), "w"), indent=1)
# Table I: backbones
BB = json.load(open(os.path.join(RES, "backbone.json")))
T1 = []
for row in [("Log. reg.", "LogReg"), ("CNN", "CNN"), ("LSTM", "LSTM"), ("Transformer", "Transformer"), ("SolarEdge", "SolarEdge"), None, ("Hybrid", "Hybrid")]:
    if row is None:
        T1.append("\\midrule"); continue
    nm, m = row
    x = BB[m]; a = x["mean"]; c = x["c25"]
    T1.append(f"{nm} & {x['params']:,}".replace(",", "\\,") + " & " + " & ".join("%.3f" % v for v in
              [a["C"]["auc"], a["M"]["auc"], a["M"]["tss"], c["C"]["auc"], c["M"]["auc"], c["M"]["tss"]]) + "\\\\")
open(os.path.join(PAP, "tab_backbone.tex"), "w").write("\n".join(T1) + "\n")
for f in ["tab_backbone", "tab_main", "tab_ext"]:
    print(open(os.path.join(PAP, f + ".tex")).read())
print(json.dumps(hdr, indent=1)); print(json.dumps(meta))
