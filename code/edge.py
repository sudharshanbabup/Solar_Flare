"""
edge.py
  python3 edge.py export   -> results/edge/solaredge_fp32.onnx, solaredge_int8.onnx, edge_inputs.npz
  python3 edge.py bench    -> latency of FP32/INT8 backbone (batch 1 and batch 8, 1 thread)
                              + cost of one DR-ACI hour (update + alert decision)
                              + INT8 vs FP32 agreement on test windows
The bench step is run on the ARM64 target; it needs only numpy and onnxruntime.
"""
import json
import os
import platform
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "edge")
os.makedirs(OUT, exist_ok=True)


def export():
    import torch
    from models import SolarEdgeOrd
    from train import load
    X, y, t, (tr, va, ca, te), _ = load()
    m = SolarEdgeOrd(C=X.shape[2])
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(OUT), "model_SolarEdge_s0.pt")))
    m.eval()

    class Prob(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.sigmoid(self.net(x))

    x = torch.randn(1, 24, X.shape[2])
    f32 = os.path.join(OUT, "solaredge_fp32.onnx")
    wrapped = Prob(m).eval()          # a new module defaults to train mode; the exporter
    torch.onnx.export(wrapped, x, f32, input_names=["x"], output_names=["p"],
                      dynamic_axes={"x": {0: "b"}, "p": {0: "b"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    # INT8 weights for the LSTM and dense layers (about 90% of the parameters). The two small
    # convolutions stay FP32 because ONNX Runtime has no ConvInteger kernel on ARM64.
    quantize_dynamic(f32, os.path.join(OUT, "solaredge_int8.onnx"), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm", "LSTM"])
    m.eval()                          # restores eval mode after export (dropout, BN stats)
    k = np.nonzero(te & (y >= 0))[0]
    rng = np.random.default_rng(0)
    k = np.sort(rng.choice(k, 20000, replace=False))
    with torch.no_grad():
        p_ref = torch.sigmoid(m(torch.from_numpy(X[k]))).numpy()
    np.savez_compressed(os.path.join(OUT, "edge_inputs.npz"), X=X[k], y=y[k], p_ref=p_ref)
    print("exported", os.listdir(OUT))


def auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bench():
    import onnxruntime as ort
    d = np.load(os.path.join(OUT, "edge_inputs.npz"))
    X, y, p_ref = d["X"], d["y"], d["p_ref"]
    res = {"machine": platform.machine(), "processor": platform.processor(),
           "onnxruntime": ort.__version__, "python": platform.python_version()}
    for name in ["fp32", "int8"]:
        f = os.path.join(OUT, f"solaredge_{name}.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
        r = {"size_kB": os.path.getsize(f) / 1024}
        for b in [1, 8]:
            xb = X[:b]
            for _ in range(50):
                s.run(None, {"x": xb})
            ts = []
            for i in range(1000):
                xb = X[(i * b) % (len(X) - b):(i * b) % (len(X) - b) + b]
                t0 = time.perf_counter()
                s.run(None, {"x": xb})
                ts.append(time.perf_counter() - t0)
            ts = np.array(ts) * 1e3
            r[f"b{b}_median_ms"] = float(np.median(ts))
            r[f"b{b}_p99_ms"] = float(np.percentile(ts, 99))
        p = np.concatenate([s.run(None, {"x": X[i:i + 512]})[0] for i in range(0, len(X), 512)])
        r["max_abs_diff_vs_torch"] = float(np.abs(p - p_ref).max())
        r["auc_M"] = float(auc(p[:, 1], y >= 2))
        r["auc_M_ref"] = float(auc(p_ref[:, 1], y >= 2))
        res[name] = r
    # DR-ACI cost: one hour = 8 reveals (updates) + 8 decisions over 3 levels
    tau = np.array([0.1, 0.1, 0.1]); eta = np.array([0.005, 0.005, 0.005]); al = 0.1
    U = np.random.default_rng(0).uniform(size=(8, 3)); c = np.array([0, 1, 2, 0, 3, 1, 0, 2])
    def hour(tau):
        # decisions for 8 regions, then 8 delayed labels arrive and update the thresholds
        A = [int(np.nonzero(U[i] >= tau)[0].max() + 1) if (U[i] >= tau).any() else 0 for i in range(8)]
        for i in range(8):
            for l in range(3):
                if c[i] >= l + 1:
                    tau[l] -= eta[l] * (float(A[i] < l + 1) - al)
        return A
    for _ in range(100):
        hour(tau)
    t0 = time.perf_counter()
    for _ in range(10000):
        hour(tau)
    res["draci_hour_us"] = (time.perf_counter() - t0) / 10000 * 1e6
    res["draci_state_bytes"] = 3 * 8 * 2   # three thresholds and three step sizes (float64)
    json.dump(res, open(os.path.join(OUT, f"edge_bench_{platform.machine()}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"export": export, "bench": bench}[sys.argv[1]]()
