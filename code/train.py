"""
train.py  --model SolarEdge --seed 0
Chronological splits by issuance time (24 h gap before every boundary so no label
window crosses into the next split):
  train : 2010-05 .. 2013-06      val (early stopping) : 2013-07 .. 2013-12
  cal   : 2014 (thresholds, conformal calibration)     test stream : 2015-01 .. 2018-12
Writes probabilities p_l = P(class >= l) for every sample (also unknown-label ones,
needed for the full-disk score) to results/probs_<model>_s<seed>.npz.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from models import MODELS, n_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA", "../data/proc")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

B = {"train_end": "2013-07-01", "val_end": "2014-01-01", "cal_end": "2015-01-01"}


def ts(s):
    return int(np.datetime64(s, "s").astype(np.int64))


def splits(t):
    g = 24 * 3600
    tr = t < ts(B["train_end"]) - g
    va = (t >= ts(B["train_end"])) & (t < ts(B["val_end"]) - g)
    ca = (t >= ts(B["val_end"])) & (t < ts(B["cal_end"]) - g)
    te = t >= ts(B["cal_end"])
    return tr, va, ca, te


def load():
    d = np.load(os.path.join(DATA, "ar_samples.npz"))
    X, y, t = d["X"], d["y"].astype(int), d["t"]
    tr, va, ca, te = splits(t)
    mu = np.nanmean(X[tr].reshape(-1, X.shape[2]), 0)
    sd = np.nanstd(X[tr].reshape(-1, X.shape[2]), 0) + 1e-6
    X = np.nan_to_num((X - mu) / sd).astype(np.float32)
    return X, y, t, (tr, va, ca, te), d


def targets(y):
    return np.stack([(y >= l) for l in (1, 2, 3)], 1).astype(np.float32)


def predict(model, X, bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SolarEdge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--sub", type=int, default=3, help="keep every sub-th training sample")
    ap.add_argument("--noise", type=float, default=0.1, help="Gaussian input noise std")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(int(os.environ.get("NT", "2")))
    X, y, t, (tr, va, ca, te), _ = load()
    trk = tr & (y >= 0)
    vak = va & (y >= 0)
    idx_tr = np.nonzero(trk)[0][::a.sub]
    Xtr, Ytr = X[idx_tr], targets(y[idx_tr])
    Xva, yva = X[vak], y[vak]
    model = MODELS[a.model](C=X.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-5)
    best, best_state, bad, log = -1, None, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        t0 = time.time()
        tot = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            xb = torch.from_numpy(Xtr[idx])
            if a.noise > 0:
                xb = xb + a.noise * torch.randn_like(xb)
            yb = torch.from_numpy(Ytr[idx])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pv = predict(model, Xva)
        auc = np.mean([roc_auc_score(yva >= l, pv[:, l - 1]) for l in (1, 2)])
        log.append(dict(epoch=ep, loss=tot / len(Xtr), val_auc_CM=auc, sec=time.time() - t0))
        print(log[-1], flush=True)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    P = predict(model, X)
    tag = f"{a.model}_s{a.seed}{a.tag}"
    np.savez_compressed(os.path.join(RES, f"probs_{tag}.npz"), P=P.astype(np.float32))
    torch.save(best_state, os.path.join(RES, f"model_{tag}.pt"))
    json.dump(dict(model=a.model, seed=a.seed, params=n_params(model), log=log,
                   best_val_auc=best), open(os.path.join(RES, f"trainlog_{tag}.json"), "w"), indent=1)
    print("saved", tag, "params", n_params(model))


if __name__ == "__main__":
    main()
