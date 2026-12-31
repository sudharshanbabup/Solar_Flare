"""make_proc18.py SRC DST: drops the seven Lorentz-force channels of the SWAN archive
(not JSOC keywords, so unavailable after 2018 or in near real time) and keeps the 17 JSOC
SHARP keywords plus the log X-ray flux (18 channels). Other files are copied unchanged."""
import os, sys, shutil, numpy as np
from c25_common import LORENTZ
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
d = dict(np.load(os.path.join(src, "ar_samples.npz")))
keep = np.array([c not in LORENTZ for c in d["channels"]])
d["X"] = d["X"][:, :, keep]; d["channels"] = d["channels"][keep]
np.savez_compressed(os.path.join(dst, "ar_samples.npz"), **d)
for f in os.listdir(src):
    if f != "ar_samples.npz":
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))
print("channels", list(d["channels"]), d["X"].shape)
