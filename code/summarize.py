"""summarize.py: prints the numbers quoted in the paper (results/summary.txt)."""
import json, os
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
J = lambda f: json.load(open(os.path.join(RES, f)))
F = lambda v: "  -  " if v is None else "%.3f" % v
out = {}
bb = J("backbone.json"); print("== backbones")
for m, r in bb.items():
    print(m, r["params"], {l: {k: round(v, 3) for k, v in r["mean"][l].items()} for l in "CM"}, "std", {l: {k: round(v, 3) for k, v in r["std"][l].items()} for l in "CM"},
          "c25", {l: {k: round(v, 3) for k, v in r["c25"][l].items()} for l in "CM"} if "c25" in r else "")
M = J("stream_main.json")[0]
print("\n== main (alpha 0.1, kappa 0.1)")
for s in ("AR", "FD"):
    print(s, "eta", M[s]["_eta"], json.dumps(M[s]["_var"]))
    for l in "CMX":
        for m, r in M[s].items():
            if m.startswith("_"):
                continue
            r = r[l]; p = list(r["phases"].values())
            print(f"{s}-{l} {m:16s} n={r['n_pos']} fl={r['n_events']} MR={F(r['fnr'])} ({F(p[0]['fnr'])}/{F(p[1]['fnr'])}) perflare={F(r['ev_fnr'])} ({F(p[0]['ev_fnr'])}/{F(p[1]['ev_fnr'])}) "
                  f"det={F(r['ev_detect'])} FAR={F(r['far'])} ({F(p[0]['far'])}/{F(p[1]['far'])}) Q={r['Q']} bound={F(r.get('bound'))} wmr={F(r.get('wmr'))} ({F(p[0].get('wmr'))}/{F(p[1].get('wmr'))}) "
                  f"low={F(r.get('wmr_lower'))} ({F(p[0].get('wmr_lower'))}/{F(p[1].get('wmr_lower'))}) blockbound=({F(p[0].get('block_bound'))}/{F(p[1].get('block_bound'))}) Qw={F(r.get('Qw'))}")
        print()
print("== yearly MR and FAR")
for s, l in (("AR", "C"), ("AR", "M"), ("FD", "M"), ("FD", "X")):
    for m in ("Fixed-TSS", "SC", "RC", "PID", "DtACI", "DR-ACI", "DR-ACI-E", "DR-ACI-frozen", "DR-ACI-rank", "DR-ACI-E-rank"):
        y = M[s][m][l]["yearly"]
        print(f"{s}-{l} {m:14s} " + " ".join(f"{k}:{F(v['fnr'])}/{F(v['ev_fnr'])}/{F(v['far'])}" for k, v in y.items()))
for nm in ("kappa", "latency"):
    print("\n==", nm)
    for k, r in J(f"stream_{nm}.json").items():
        r = r[0]
        print(k, " | ".join(f"{s}-{l} {m} {F(r[s][m][l]['fnr'])}/{F(r[s][m][l]['ev_fnr'])}/{F(r[s][m][l]['far'])} Q{r[s][m][l]['Q']} b{F(r[s][m][l].get('bound'))}"
                            for s, l in (("AR", "C"), ("AR", "M"), ("FD", "M"), ("FD", "X")) for m in ("DR-ACI", "DR-ACI-E")))
sc = J("stream_scale.json")
for nm in ("window", "omega", "T"):
    print("\n== sensitivity:", nm)
    for k, r in sc[nm].items():
        print(k, " | ".join(f"{s}-{l} {m} {F(r[s][m][l]['fnr'])}/{F(r[s][m][l]['ev_fnr'])}/{F(r[s][m][l]['far'])}" for s, l in (("AR", "C"), ("AR", "M"), ("FD", "M"), ("FD", "X")) for m in ("DR-ACI", "DR-ACI-E")))
print("\n== alpha")
al = J("stream_alpha.json"); out["alpha"] = {a: {} for a in al}
for a, r in al.items():
    r = r[0]; print(a, " ".join(f"{m}:{F(r['AR'][m]['C']['phases']['decline 2015-18']['fnr'])}/{F(r['AR'][m]['C']['phases']['rise 2019-24']['fnr'])}/{F(r['AR'][m]['C']['far'])}" for m in ("SC", "RC", "PID", "DtACI", "DR-ACI")))
print("\n== every backbone (seed 0)")
for m, r in J("stream_backbone.json").items():
    print(m, " ".join(f"{c}:{F(r['AR'][c]['C']['fnr'])}/dec {F(r['AR'][c]['C']['phases']['decline 2015-18']['fnr'])}/{F(r['AR'][c]['C']['far'])}" for c in ("SC", "DR-ACI")))
print("\n== oracle FAR at the miss rate of DR-ACI and DR-ACI-E")
import numpy as np
fr = J("frontier.json")
for k, rows in fr.items():
    s, l = k.split("-"); rows = rows[0]
    for m, q in (("DR-ACI", "mr"), ("DR-ACI-E", "evmr")):
        x = np.array([r[q] for r in rows]); y = np.array([r["far"] for r in rows]); o = np.argsort(x)
        r = M[s][m][l]; v = r["fnr"] if q == "mr" else r["ev_fnr"]
        print(k, m, F(v), "FAR", F(r["far"]), "oracle", F(float(np.interp(v, x[o], y[o]))), "oracle at 0.1", F(float(np.interp(0.1, x[o], y[o]))))
w = J("windows.json")
print("\n== worst blocks")
for k, r in w.items():
    i = r["K"].index(r["n_decline"]); print(k, "K", r["n_decline"], "n", r["n"], {m: round(v[i], 3) for m, v in r.items() if isinstance(v, list) and m != "K"})
print("\n== bootstrap"); print(json.dumps({k: v["phases"] for k, v in J("bootstrap.json").items() if k in ("AR-C-DRACI", "AR-C-SC", "FD-M-DRACI", "FD-M-DRACIE", "FD-M-SC")}))
v = J("value.json"); r_ = v["r"]
print("\n== value FD-M: range of r with V>0, and within 0.05 of envelope")
for m in ("SC", "PID", "DtACI", "DRACI", "DRACIE", "DRACIrank"):
    a = np.array(v["FD-M"][m]); e = np.array(v["FD-M"]["Envelope"]); p = [r_[i] for i in np.nonzero(a > 0)[0]]; q = [r_[i] for i in np.nonzero(e - a < .05)[0]]
    print(m, (min(p), max(p)) if p else None, (min(q), max(q)) if q else None)
ad = J("adversary.json"); print("\n== adversary violations", sum(r["excessK"] > r["upper"] + 1e-9 for r in ad), "of", len(ad), "max at Q=64", max(r["excessK"] for r in ad if r["P"] == 64), [(r["upper"], r["lower"]) for r in ad if r["P"] == 64][0])
json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)
