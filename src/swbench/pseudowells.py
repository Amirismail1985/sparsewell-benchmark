"""Pseudo-wells assembled from segments of real logs (Section 4.5)."""
import numpy as np
from .lfm import strat_map, monotone


def build(rng, n, tf, H_target, names, sources, cfg, arrays=("ln_ai",), labels=None,
          aeb_units=None, paleo_unit=None, truncate_units=False):
    """Assemble n pseudo-wells on the fine grid tf.

    H_target : (n_h,) or (n, n_h) horizon times defining each pseudo-well's framework
    names    : horizon names matching H_target columns and sources' tops
    sources  : list of WellData (training wells only)
    arrays   : names of WellData attributes (or 'ind:<key>') to copy
    aeb_units: unit indices (k between horizon k and k+1) where segments keep
               their relative position with a jitter (Alam El Bueib)
    paleo_unit: unit index below which segments are drawn anywhere in the
               sources' Paleozoic unless keep_position_paleozoic is true
    truncate_units: stop segments at unit boundaries (used for members)
    Returns dict name -> (n, len(tf)) arrays, NaN where no source covers.
    """
    c = cfg["pseudowells"]
    lo, hi = c["seg_len_ms"]
    dt = tf[1] - tf[0]
    H_target = np.atleast_2d(H_target)
    if H_target.shape[0] == 1:
        H_target = np.repeat(H_target, n, 0)
    aeb_units = set(aeb_units or [])
    get = []
    for a in arrays:
        get.append([s.ind[a[4:]] if a.startswith("ind:") else getattr(s, a) for s in sources])
    Hs = [monotone(s.H(names)) for s in sources]
    out = {a: np.full((n, len(tf)), np.nan) for a in arrays}
    nf = len(tf)
    for p in range(n):
        Ht = monotone(H_target[p])
        i = 0
        while i < nf:
            L = int(rng.integers(lo, hi + 1) / dt)
            T = tf[i]
            k = int(np.searchsorted(Ht, T, side="right") - 1)
            if truncate_units and 0 <= k < len(Ht) - 1:
                end = int(np.searchsorted(tf, Ht[k + 1]))
                L = max(1, min(L, end - i))
            L = min(L, nf - i)
            order = rng.permutation(len(sources))
            done = False
            for j in order:
                Hj = Hs[j]
                if paleo_unit is not None and k >= paleo_unit and not c["keep_position_paleozoic"]:
                    a0 = Hj[paleo_unit]
                    a1 = sources[j].t1 - L * dt
                    if a1 <= a0:
                        continue
                    Ts = rng.uniform(a0, a1)
                else:
                    Ts = float(strat_map(np.array([T]), Ht, Hj)[0])
                    if k in aeb_units and 0 <= k < len(Hj) - 1:
                        Ts += rng.normal(0, c["aeb_position_jitter"] * (Hj[-1] - Hj[0] if not truncate_units
                                                                       else Hj[k + 1] - Hj[k]))
                si = int(round((Ts - tf[0]) / dt))
                if si < 0 or si + L > nf:
                    continue
                if not np.all(np.isfinite(get[0][j][si:si + L])):
                    continue
                for a, g in zip(arrays, get):
                    out[a][p, i:i + L] = g[j][si:si + L]
                done = True
                break
            i += L
    return out


def fill_edges(x):
    """Fill NaNs by nearest finite value along the last axis (for forward modelling)."""
    x = x.copy()
    idx = np.arange(x.shape[-1])
    for r in x:
        ok = np.isfinite(r)
        if ok.any() and not ok.all():
            r[~ok] = np.interp(idx[~ok], idx[ok], r[ok])
    return x
