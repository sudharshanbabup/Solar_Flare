"""
c25_common.py
Shared helpers for the solar-cycle-25 extension (2019-2024).
All GOES-16 fluxes are multiplied by G16_SCALE = 0.65, the SWAN/GOES-16 ratio measured on
the 2017-07..2018-12 overlap, so class
thresholds (C 1e-6, M 1e-5, X 1e-4 W/m^2) mean the same in training and test.
"""
import json
import numpy as np
import pandas as pd

C25 = "../data/c25"
JSOC = C25 + "/jsoc_sharp.parquet"
HEK = "../data/hek/hek_ssw_flares.json"
G16_SCALE = 0.65
SHARP = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX",
         "TOTFZ", "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT",
         "MEANGBZ", "MEANGBH", "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX",
         "EPSY", "EPSX", "R_VALUE"]
# The seven Lorentz-force quantities of the SWAN archive (TOTBSQ, TOTFX, TOTFY, TOTFZ, EPSX,
# EPSY, EPSZ) are computed by the archive authors and are not JSOC keywords, so they are not
# available after 2018 or in near-real time. All models use the other 17.
LORENTZ = ["TOTBSQ", "TOTFZ", "EPSZ", "TOTFY", "TOTFX", "EPSY", "EPSX"]
SHARP17 = [c for c in SHARP if c not in LORENTZ]


def slog(x):
    return np.sign(x) * np.log10(1.0 + np.abs(x))


def cls_of(flux):
    f = np.asarray(flux, float)
    return (f >= 1e-6).astype(int) + (f >= 1e-5) + (f >= 1e-4)


_XS = None


def g16_minute():
    global _XS
    if _XS is None:
        _XS = pd.read_parquet(C25 + "/g16_xrsb_1min.parquet")["xrsb"] * G16_SCALE
    return _XS


_QM = None


def xrs_map(logf):
    """Monotone quantile map from log10(0.65 x GOES-16 flux) to the SWAN (GOES-15) X-ray
    channel, fitted on hourly means of 2017-07..2018-12. Above ~1e-6 W/m^2 the map is the
    identity (the 0.65 factor already aligns the two); below it corrects the different
    background level of the two instruments. Applied only to the input feature, never to
    flare classes."""
    global _QM
    if _QM is None:
        _QM = np.load(C25 + "/xrs_qmap.npz")
        _QM = (_QM["g"], _QM["s"])
    g, s = _QM
    x = np.asarray(logf, float)
    y = np.interp(x, g, s)
    y = np.where(x < g[0], x + (s[0] - g[0]), y)
    return np.where(x > g[-1], x + (s[-1] - g[-1]), y)


def fit_xrs_map(swan_hourly, g16_hourly_raw, t0="2017-07-01", t1="2018-12-29"):
    b = pd.concat([swan_hourly.rename("s"), g16_hourly_raw.rename("g")], axis=1).loc[t0:t1].dropna()
    q = np.linspace(0.002, 0.998, 250)
    gq, sq = np.quantile(b.g, q), np.quantile(b.s, q)
    gq, sq = np.maximum.accumulate(gq), np.maximum.accumulate(sq)
    k = np.concatenate([[True], np.diff(gq) > 1e-6])
    np.savez(C25 + "/xrs_qmap.npz", g=gq[k], s=sq[k])
    global _QM
    _QM = None


def g16_hourly(how="mean", mapped=True):
    """log10 of scaled GOES-16 1-8 A flux per hour (t-1 h, t] (label = right edge),
    mapped to the SWAN channel scale (xrs_map) unless mapped=False."""
    s = np.log10(g16_minute().clip(lower=1e-9))
    if mapped:
        s = pd.Series(xrs_map(s.values), index=s.index)
    r = s.resample("1h", label="right", closed="right")
    return r.mean() if how == "mean" else r.max()


def g16_flares():
    f = pd.read_parquet(C25 + "/g16_flares.parquet")
    f["flux"] = f.peak_flux_true * G16_SCALE
    f["c"] = cls_of(f.flux)
    return f.reset_index(drop=True)


def fulldisk_labels(t_sec, H=24):
    f = g16_flares()
    f = f[f.c > 0]
    pk = f.peak_time.values.astype("datetime64[s]").astype(np.int64)
    c = f.c.values
    lo = np.searchsorted(pk, t_sec, side="right")
    hi = np.searchsorted(pk, np.asarray(t_sec) + H * 3600, side="right")
    y = np.zeros(len(t_sec), np.int8)
    for j in range(len(t_sec)):
        if hi[j] > lo[j]:
            y[j] = c[lo[j]:hi[j]].max()
    return y


def _hek_flux(s):
    try:
        return {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[s[0]] * float(s[1:])
    except Exception:
        return np.nan


def hek_flares(t0=None, t1=None, tol_min=6):
    """HEK (SSW Latest Events) flares with location; the class is taken from the matching
    GOES-16 1-min flux peak (within tol_min) x 0.65. Returns t, c, flux, noaa, lat, lon, matched."""
    d = pd.DataFrame(json.load(open(HEK)))
    d["t"] = pd.to_datetime(d.event_peaktime)
    d = d.sort_values("t").drop_duplicates("t")
    if t0 is not None:
        d = d[(d.t >= t0) & (d.t < t1)]
    g = g16_flares().sort_values("peak_time")
    gt = g.peak_time.values
    j = np.clip(np.searchsorted(gt, d.t.values), 1, len(gt) - 1)
    jj = np.where(np.abs(gt[j - 1] - d.t.values) <= np.abs(gt[j] - d.t.values), j - 1, j)
    dt = np.abs(gt[jj] - d.t.values) / np.timedelta64(1, "m")
    ok = dt <= tol_min
    # Class: peak of the scaled GOES-16 1-min flux within +-tol_min of the HEK peak. The
    # GOES-16 event list (flsum) separates fewer overlapping flares in busy periods, so a
    # direct read of the flux is used instead of matching list entries.
    m = g16_minute()
    mt = m.index.values
    lo = np.searchsorted(mt, d.t.values - np.timedelta64(tol_min, "m"))
    hi = np.searchsorted(mt, d.t.values + np.timedelta64(tol_min, "m"), side="right")
    mv = m.values
    flux = np.array([np.nanmax(mv[a:b]) if b > a and np.isfinite(mv[a:b]).any() else np.nan for a, b in zip(lo, hi)])
    out = pd.DataFrame(dict(t=d.t.values, flux=flux, hek_flux=d.fl_goescls.map(_hek_flux).values,
                            noaa=d.ar_noaanum.fillna(0).astype(int).values,
                            lat=d.hgs_y.astype(float).values, lon=d.hgs_x.astype(float).values, matched=ok))
    out["c"] = cls_of(out.flux.fillna(0))
    return out.reset_index(drop=True)


def _gcd(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    return np.rad2deg(np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1)))


def attribute(fl, J, rule="noaa+space", dmax=15.0):
    """Map each flare to one HARP present at the flare hour.
    noaa:  the HARP whose NOAA_ARS list contains the flare's NOAA number;
    space: the HARP whose flux-weighted centre is nearest (great circle <= dmax deg);
    noaa+space: noaa, falling back to space for flares without a usable NOAA number."""
    J = J[["t", "HARPNUM", "NOAA_ARS", "LAT_FWT", "LON_FWT"]]
    byh = {k: g for k, g in J.groupby("t")}
    harp = np.full(len(fl), -1, np.int64)
    for i, r in enumerate(fl.itertuples()):
        hr = r.t.floor("h")
        g = byh.get(hr)
        if g is None:
            g = byh.get(hr + pd.Timedelta("1h"))
        if g is None or len(g) == 0:
            continue
        d = _gcd(r.lat, r.lon, g.LAT_FWT.values, g.LON_FWT.values)
        if rule in ("noaa", "noaa+space") and r.noaa > 0:
            # SSW Latest Events gives the last four digits of the NOAA number (12673 -> 2673)
            k = np.array([any(x.strip().isdigit() and int(x) % 10000 == r.noaa % 10000
                              for x in str(a).split(",")) for a in g.NOAA_ARS.values])
            if k.any():
                harp[i] = g.HARPNUM.values[k][np.argmin(np.where(np.isnan(d[k]), 1e9, d[k]))]
                continue
            if rule == "noaa":
                continue
        if rule == "noaa":
            continue
        if np.isfinite(d).any() and np.nanmin(d) <= dmax:
            harp[i] = g.HARPNUM.values[np.nanargmin(d)]
    o = fl.copy()
    o["harp"] = harp
    return o[o.harp >= 0]
