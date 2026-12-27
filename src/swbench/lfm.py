"""Low-frequency model: well impedance interpolated in stratigraphic time
between horizons, then low-pass filtered (Section 4.4)."""
import numpy as np
from .sig import butter_filter


def monotone(h, gap=0.5):
    h = np.asarray(h, float).copy()
    for i in range(1, len(h)):
        h[i] = max(h[i], h[i - 1] + gap)
    return h


def strat_map(T, H_target, H_well):
    """Map times T at a target location to a well by piecewise-linear
    stretching between corresponding horizons; constant offsets outside."""
    Ht, Hw = monotone(H_target), monotone(H_well)
    out = np.interp(T, Ht, Hw)
    out = np.where(T < Ht[0], T - Ht[0] + Hw[0], out)
    out = np.where(T > Ht[-1], T - Ht[-1] + Hw[-1], out)
    return out


class WellLFMData:
    """Well impedance prepared for the low-frequency model."""

    def __init__(self, well, horizon_names, log_smooth_hz=30.0):
        self.name = well.name
        self.x, self.y = well.x, well.y
        self.t = well.t_seis
        self.ln_ai = butter_filter(well_clean_lnai(well), 1.0, high=log_smooth_hz)
        self.H = np.array([well.top_seis(h) for h in horizon_names])


def well_clean_lnai(well, cali_max=10.0):
    """ln AI with washed-out samples (caliper above cali_max) interpolated."""
    v = well.ln_ai.copy()
    bad = well.logs["CALI"].to_numpy() > cali_max
    if bad.any() and (~bad).sum() > 2:
        i = np.arange(len(v))
        v[bad] = np.interp(i[bad], i[~bad], v[~bad])
    return v


def lfm(t, H_trace, x, y, wells, power=2.0, cutoff_hz=6.0, min_dist=50.0):
    """Low-frequency model on time grid t for one trace or a batch.

    H_trace : (n_h,) or (n_tr, n_h) horizon times at the trace(s)
    x, y    : scalar or (n_tr,) trace coordinates
    wells   : list of WellLFMData
    """
    H_trace = np.atleast_2d(H_trace)
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    ntr = H_trace.shape[0]
    num = np.zeros((ntr, len(t))); den = np.zeros((ntr, len(t)))
    for w in wells:
        d = np.maximum(np.hypot(x - w.x, y - w.y), min_dist)
        wt = 1.0 / d ** power
        for i in range(ntr):
            tw = strat_map(t, H_trace[i], w.H)
            v = np.interp(tw, w.t, w.ln_ai, left=np.nan, right=np.nan)
            ok = np.isfinite(v)
            num[i, ok] += wt[i] * v[ok]; den[i, ok] += wt[i]
    m = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    for i in range(ntr):  # extend beyond well coverage with the nearest value
        r = m[i]; ok = np.isfinite(r)
        if not ok.all():
            idx = np.arange(len(r))
            r[~ok] = np.interp(idx[~ok], idx[ok], r[ok])
    return butter_filter(m, t[1] - t[0], high=cutoff_hz, axis=-1)


def horizon_correction(H_line_at_wells, wells, x, y, power=2.0, min_dist=50.0):
    """IDW interpolation of (well top - interpreted horizon) misfits.

    H_line_at_wells : (n_wells, n_h) interpreted horizon times at each well's trace
    Returns (n_tr, n_h) corrections at trace coordinates x, y.
    """
    x = np.atleast_1d(x); y = np.atleast_1d(y)
    mis = np.array([w.H for w in wells]) - H_line_at_wells
    num = 0; den = 0
    for w, m in zip(wells, mis):
        wt = 1.0 / np.maximum(np.hypot(x - w.x, y - w.y), min_dist) ** power
        num = num + wt[:, None] * m[None, :]; den = den + wt[:, None]
    return num / den
