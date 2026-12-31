import numpy as np
EPOCH = np.datetime64("2000-01-01T12:00:00")
def tconv(v): return (EPOCH + (np.asarray(v, float) * 1e6).astype("timedelta64[us]")).astype("datetime64[s]")
