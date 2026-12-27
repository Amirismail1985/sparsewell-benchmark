"""Facies and impedance in the logs (Section 4.1, results in Section 5.2)."""
import numpy as np
from .facies import auc, SHALE, SAND_RES, SAND_TIGHT, FACIES_NAMES
from .sig import spearman_test
from .benchmark import finite_filter


def interval_mask(wd, tf, top, base=None):
    b = wd.tops[base] if base else wd.t1
    return (tf >= wd.tops[top]) & (tf < b) & wd.cover & ~wd.washout


def well_stats(ctx, wd):
    cfg = ctx.cfg["facies"]
    tf = ctx.tf
    out = {"well": wd.name}
    ai = wd.ln_ai_raw
    f = wd.facies
    for reg, (top, base) in {"AEB": ("AEB-1", "Masajid"), "Paleozoic": ("Paleozoic", None)}.items():
        m = interval_mask(wd, tf, top, base)
        rs = m & (f == SAND_RES); sh = m & (f == SHALE); ts = m & (f == SAND_TIGHT)
        n_ok = lambda a: a.sum() >= cfg["min_samples"]
        out[f"{reg}_auc_res_vs_shale"] = auc(ai[rs | sh], (f == SAND_RES)[rs | sh]) if n_ok(rs) and n_ok(sh) else np.nan
        out[f"{reg}_auc_res_vs_tight"] = auc(ai[rs | ts], (f == SAND_RES)[rs | ts]) if n_ok(rs) and n_ok(ts) else np.nan
        key = "shale" if reg == "AEB" else "res_sand"
        for bname, band in (("full", cfg["band_full_hz"]), ("seismic", cfg["band_seismic_hz"])):
            a = finite_filter(np.where(wd.cover, wd.ln_ai, np.nan), 1.0, band)
            v = finite_filter(wd.ind[key], 1.0, band)
            s = interval_mask(wd, tf, top, base)[::ctx.step]
            rho, p, neff = spearman_test(a[::ctx.step][s], v[::ctx.step][s])
            out[f"{reg}_{key}_rho_{bname}"] = rho
            out[f"{reg}_{key}_p_{bname}"] = p
            out[f"{reg}_{key}_neff_{bname}"] = neff
        out[f"{reg}_{key}_fraction"] = float(np.nanmean(wd.ind[key][m])) if m.any() else np.nan
        # median bed thickness of reservoir sand (ms of two-way time)
        if reg == "Paleozoic":
            x = (f == SAND_RES) & m
            runs = np.diff(np.r_[0, x.astype(int), 0])
            st, en = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
            out["Paleozoic_res_bed_median_ms"] = float(np.median(en - st)) if len(st) else np.nan
    return out


def facies_samples(ctx, wd, top, base):
    m = interval_mask(wd, ctx.tf, top, base)
    return {FACIES_NAMES[k]: np.exp(wd.ln_ai_raw[m & (wd.facies == k)]) for k in FACIES_NAMES}
