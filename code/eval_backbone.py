"""
eval_backbone.py
Region-level skill of the backbones on the 2015-2018 test samples (labelled only).
Thresholds for TSS/HSS are fixed on the 2014 calibration year (no test tuning).
Also fits a logistic-regression baseline on window summary statistics.
Writes results/backbone.json.
"""
import glob
import json
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from train import load, RES

LEV = {"C": 1, "M": 2}


def skill(p, y, thr):
    a = p >= thr
    tp = np.sum(a & y); fn = np.sum(~a & y); fp = np.sum(a & ~y); tn = np.sum(~a & ~y)
    tss = tp / (tp + fn) - fp / (fp + tn)
    hss = 2 * (tp * tn - fp * fn) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    return float(tss), float(hss)


def best_thr(p, y):
    cand = np.unique(np.quantile(p, np.linspace(0.5, 0.9999, 600)))
    return max(cand, key=lambda th: skill(p, y, th)[0])


def evaluate(P, y, tr, ca, te):
    out = {}
    for name, l in LEV.items():
        yy = y >= l
        clim = yy[tr & (y >= 0)].mean()
        k = te & (y >= 0)
        kc = ca & (y >= 0)
        thr = best_thr(P[kc, l - 1], yy[kc])
        tss, hss = skill(P[k, l - 1], yy[k], thr)
        bs = np.mean((P[k, l - 1] - yy[k]) ** 2)
        bs0 = np.mean((clim - yy[k]) ** 2)
        out[name] = dict(auc=float(roc_auc_score(yy[k], P[k, l - 1])), tss=tss, hss=hss,
                         bss=float(1 - bs / bs0))
    return out


def lr_probs(X, y, tr):
    """Logistic regression on [last step, window mean, window slope] features, one model
    per level; monotone output enforced by a running minimum across levels."""
    F = np.concatenate([X[:, -1], X.mean(1), X[:, -1] - X[:, 0]], 1)
    k = np.nonzero(tr & (y >= 0))[0][::3]
    P = np.zeros((len(X), 3))
    for l in range(3):
        m = LogisticRegression(max_iter=2000, C=0.1)
        m.fit(F[k], y[k] >= l + 1)
        P[:, l] = m.predict_proba(F)[:, 1]
    P[:, 1] = np.minimum(P[:, 1], P[:, 0])
    P[:, 2] = np.minimum(P[:, 2], P[:, 1])
    return P


if __name__ == "__main__":
    X, y, t, (tr, va, ca, te), _ = load()
    res = {}
    P = lr_probs(X, y, tr)
    np.savez_compressed(os.path.join(RES, "probs_LogReg_s0.npz"), P=P.astype(np.float32))
    res["LogReg"] = {"params": 3 * (3 * X.shape[2] + 1), "seeds": [evaluate(P, y, tr, ca, te)]}
    Ph = 0.5 * np.mean([np.load(os.path.join(RES, f"probs_SolarEdge_s{s}.npz"))["P"] for s in (0, 1, 2)], 0) + 0.5 * P
    n_se = json.load(open(os.path.join(RES, "trainlog_SolarEdge_s0.json")))["params"] if os.path.exists(os.path.join(RES, "trainlog_SolarEdge_s0.json")) else 115812
    res["Hybrid"] = {"params": 3 * n_se + res["LogReg"]["params"], "seeds": [evaluate(Ph, y, tr, ca, te)]}
    for m in ["SolarEdge", "LSTM", "CNN", "Transformer"]:
        fs = sorted(glob.glob(os.path.join(RES, f"probs_{m}_s[0-9].npz")))
        if not fs:
            continue
        logs = [json.load(open(f.replace("probs_", "trainlog_").replace(".npz", ".json"))) for f in fs]
        res[m] = {"params": logs[0]["params"],
                  "seeds": [evaluate(np.load(f)["P"], y, tr, ca, te) for f in fs]}
    for m, r in res.items():
        line = f"{m:12s} params={r['params']:7d}"
        for lev in LEV:
            for met in ["auc", "tss", "hss", "bss"]:
                v = [s[lev][met] for s in r["seeds"]]
                r.setdefault("mean", {}).setdefault(lev, {})[met] = float(np.mean(v))
                r.setdefault("std", {}).setdefault(lev, {})[met] = float(np.std(v))
                line += f" {lev}-{met}={np.mean(v):.3f}+-{np.std(v):.3f}"
        print(line)
    # cycle 25 (2019-2024, JSOC + GOES-16): same frozen models, thresholds still from 2014
    import c25_common as cc
    yc = np.load(cc.C25 + "/ar_samples_c25.npz")["y"].astype(int)
    kc = yc >= 0
    for m, r in res.items():
        files = ([os.path.join(RES, "probs_LogReg_s0_c25.npz")] if m == "LogReg" else
                 [os.path.join(RES, "probs_Hybrid_s0_c25.npz")] if m == "Hybrid" else
                 sorted(glob.glob(os.path.join(RES, f"probs_{m}_s[0-9]_c25.npz"))))
        Ps = [np.load(f)["P"] for f in files if os.path.exists(f)]
        if not Ps:
            continue
        Pcal = ([P] if m == "LogReg" else [Ph] if m == "Hybrid" else
                [np.load(f.replace("_c25", ""))["P"] for f in files])
        seeds = []
        for Pc, P0 in zip(Ps, Pcal):
            o = {}
            for name, l in LEV.items():
                kc0 = ca & (y >= 0)
                thr = best_thr(P0[kc0, l - 1], y[kc0] >= l)
                tss, hss = skill(Pc[kc, l - 1], yc[kc] >= l, thr)
                o[name] = dict(auc=float(roc_auc_score(yc[kc] >= l, Pc[kc, l - 1])), tss=tss, hss=hss)
            seeds.append(o)
        r["c25"] = {lev: {met: float(np.mean([s_[lev][met] for s_ in seeds])) for met in ["auc", "tss", "hss"]} for lev in LEV}
        print(f"{m:12s} cycle25", " ".join(f"{lev}-{k}={v:.3f}" for lev in LEV for k, v in r["c25"][lev].items()))
    json.dump(res, open(os.path.join(RES, "backbone.json"), "w"), indent=1)
