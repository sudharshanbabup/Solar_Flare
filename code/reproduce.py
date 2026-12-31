"""reproduce.py: reruns the alert layer on the saved score streams (results/streams) and prints
miss rate / false alarm rate per method. No raw data needed."""
import numpy as np
import stream as st
from load_streams import load

METHODS = ["Fixed-TSS", "SC", "RC", "M-ACI", "PID", "PID-rank", "DtACI", "DR-ACI", "DR-ACI-E", "DR-ACI-rank"]
STREAMS = [("AR", "AR", "regions, 2015 to 2024"), ("FD", "FD", "full disk, 2015 to 2024"),
           ("C22", "FD", "full disk, decline of cycle 22"), ("C23", "FD", "full disk, decline of cycle 23"),
           ("D25", "FD", "full disk, 2025 to 2026 (held out)")]

for name, kind, title in STREAMS:
    res, _ = st.run_all({kind: load(name)}, np.full(3, 0.1), 0.1, methods_subset=METHODS)
    levels = "CMX" if name in ("AR", "FD") else "MX"
    print(f"\n{title}\n{'method':12}" + "".join(f"{l + ' MR/FAR':>14}" for l in levels))
    for m in METHODS:
        print(f"{m:12}" + "".join(f"{res[kind][m][l]['fnr']:8.3f}/{res[kind][m][l]['far']:.3f}" for l in levels))
