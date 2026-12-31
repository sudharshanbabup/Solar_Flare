"""
predict_c25.py
Applies the frozen backbones (trained on 2010-05..2013-06, no retraining) to the cycle-25
region samples. Normalisation statistics and the logistic-regression baseline are exactly
those of the original pipeline (training split of the SWAN archive).
Writes results/probs_<model>_s<seed>_c25.npz and probs_Hybrid_s0_c25.npz.
"""
import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from models import MODELS
from train import load, predict, RES, DATA
from eval_backbone import lr_probs
import c25_common as cc

torch.set_num_threads(2)
d = np.load(os.path.join(DATA, "ar_samples.npz"))
X0 = d["X"]
y0 = d["y"].astype(int)
from train import splits
tr = splits(d["t"])[0]
mu = np.nanmean(X0[tr].reshape(-1, X0.shape[2]), 0)
sd = np.nanstd(X0[tr].reshape(-1, X0.shape[2]), 0) + 1e-6
c = np.load(cc.C25 + "/ar_samples_c25.npz")
Xc = np.nan_to_num((c["X"] - mu) / sd).astype(np.float32)
yc = c["y"].astype(int)
X0n = np.nan_to_num((X0 - mu) / sd).astype(np.float32)
del X0

out = {}
for m in ["SolarEdge", "LSTM", "CNN", "Transformer"]:
    for s in (0, 1, 2):
        f = os.path.join(RES, f"model_{m}_s{s}.pt")
        if not os.path.exists(f):
            continue
        net = MODELS[m](C=Xc.shape[2])
        net.load_state_dict(torch.load(f))
        P = predict(net, Xc)
        np.savez_compressed(os.path.join(RES, f"probs_{m}_s{s}_c25.npz"), P=P.astype(np.float32))
        out[f"{m}_s{s}"] = P
# logistic regression: same fit as eval_backbone (training split), applied to both sets
Xall = np.concatenate([X0n, Xc])
yall = np.concatenate([y0, yc])
trall = np.concatenate([tr, np.zeros(len(Xc), bool)])
Plr = lr_probs(Xall, yall, trall)[len(X0n):]
chk = np.load(os.path.join(RES, "probs_LogReg_s0.npz"))["P"]
Plr0 = lr_probs(X0n, y0, tr)
print("LogReg refit reproduces stored probs:", float(np.abs(Plr0 - chk).max()))
np.savez_compressed(os.path.join(RES, "probs_LogReg_s0_c25.npz"), P=Plr.astype(np.float32))
out["LogReg"] = Plr
Ph = 0.5 * np.mean([out[f"SolarEdge_s{s}"] for s in (0, 1, 2)], 0) + 0.5 * Plr
np.savez_compressed(os.path.join(RES, "probs_Hybrid_s0_c25.npz"), P=Ph.astype(np.float32))
out["Hybrid"] = Ph
k = yc >= 0
for name, P in out.items():
    print(name, " ".join(f"AUC{l}={roc_auc_score(yc[k] >= l, P[k, l - 1]):.3f}" for l in (1, 2, 3)))
