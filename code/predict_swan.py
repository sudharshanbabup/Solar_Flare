"""predict_swan.py: applies the stored checkpoints results/model_*.pt to every SWAN sample (no
retraining) and writes results/probs_<model>_s<seed>.npz, as train.py does after training."""
import os, numpy as np, torch
from train import load, predict, RES
from models import MODELS
torch.set_num_threads(2)
X, y, t, _, _ = load()
for m in ["SolarEdge", "LSTM", "CNN", "Transformer"]:
    for s in (0, 1, 2):
        net = MODELS[m](C=X.shape[2]); net.load_state_dict(torch.load(os.path.join(RES, f"model_{m}_s{s}.pt")))
        np.savez_compressed(os.path.join(RES, f"probs_{m}_s{s}.npz"), P=predict(net, X).astype(np.float32))
        print("predicted", m, s, flush=True)
