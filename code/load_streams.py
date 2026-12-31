"""load_streams.py: reads the saved score streams (results/streams/stream_<AR|FD|C21|C22|C23>.npz), so the
alert layer can be rerun without rebuilding the data. Example:
    from load_streams import load; import stream as st, numpy as np
    res, _ = st.run_all({"FD": load("FD")}, np.full(3, 0.1), 0.1)
P: probabilities, U: ranks among calibration positives, W: weights per flare, c: class 0 to 3."""
import os, numpy as np
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "streams")


def load(name):
    z = np.load(os.path.join(D, f"stream_{name}.npz")); out = {"cal": {}, "test": {}}
    for k in z.files:
        part, key = k.split("_"); v = z[k]
        out[part][key] = v.astype(int) if key in ("c", "E") else v.astype(float)
    return out
