"""Facies from logs (Section 4.1)."""
import numpy as np
from sklearn.metrics import roc_auc_score

SHALE, SAND_RES, SAND_TIGHT, CARBONATE = 0, 1, 2, 3
FACIES_NAMES = {SHALE: "shale/siltstone", SAND_RES: "reservoir sand",
                SAND_TIGHT: "tight sand", CARBONATE: "carbonate"}


def gamma_ray_index(gr, p_clean=5, p_shale=95):
    """IGR with the 5th/95th percentiles of the well's GR as clean/shale values."""
    gr = np.asarray(gr, float)
    lo, hi = np.nanpercentile(gr, [p_clean, p_shale])
    return np.clip((gr - lo) / (hi - lo), 0, 1)


def larionov_older(igr):
    """Eq. (1): Vsh = 0.33 (2^(2 IGR) - 1), Larionov (1969) for older rocks."""
    return 0.33 * (2.0 ** (2.0 * np.asarray(igr, float)) - 1.0)


def classify(gr, rhob, nphi, pef, phie, vsh_cut=0.35, phi_cut=0.10,
             pef_carbonate=3.5, rho_ma_sand=2.65, rho_fl=1.0):
    """Facies per sample: shale/siltstone, reservoir sand, tight sand, carbonate.

    Clean samples (Vsh < vsh_cut) are split into sand and carbonate with the
    photoelectric factor and the density-neutron separation (sandstone-matrix
    density porosity minus neutron porosity). Defaults: PEF >= 3.5 b/e or a
    separation below -0.06 (neutron reading above density porosity of a
    sandstone matrix by 6 p.u.) marks carbonate. The manuscript states the
    principle but not the thresholds.
    """
    vsh = larionov_older(gamma_ray_index(gr))
    dphi = (rho_ma_sand - np.asarray(rhob, float)) / (rho_ma_sand - rho_fl)
    sep = dphi - np.asarray(nphi, float)
    fac = np.full(len(vsh), SAND_TIGHT, int)
    carb = (np.asarray(pef) >= pef_carbonate) | (sep < -0.06) & (np.asarray(pef) > 3.0)
    fac[carb] = CARBONATE
    sand = ~carb
    fac[sand & (np.asarray(phie) >= phi_cut)] = SAND_RES
    fac[vsh >= vsh_cut] = SHALE
    return fac, vsh


def auc(values, labels_pos):
    """AUC of 'values' separating positives (True) from negatives; 0.5 = none.

    Returned as P(value_pos < value_neg) so that 1 means positives have lower
    impedance, which is the convention used for reservoir sand in the paper
    (low impedance). Values below 0.5 therefore mean the opposite ordering.
    """
    labels_pos = np.asarray(labels_pos, bool)
    if labels_pos.all() or (~labels_pos).all():
        return np.nan
    return float(roc_auc_score(labels_pos, -np.asarray(values, float)))
