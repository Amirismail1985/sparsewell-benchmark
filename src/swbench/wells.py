"""Well data on the common fine (1 ms) seismic-time grid."""
import numpy as np
from .facies import classify, SHALE, SAND_RES, SAND_TIGHT
from .lfm import well_clean_lnai


class WellData:
    def __init__(self, well, tf, cfg, horizon_names):
        fc = cfg["facies"]
        self.name, self.x, self.y = well.name, well.x, well.y
        self.line, self.trace = well.line, well.trace
        self.tops = {h: well.top_seis(h) for h in horizon_names}
        lg = well.logs
        fac, vsh = classify(lg.GR.to_numpy(), lg.RHOB.to_numpy(), lg.NPHI.to_numpy(), lg.PEF.to_numpy(),
                            lg.PHIE.to_numpy(), fc["vsh_cut"], fc["phi_cut"], fc["pef_carbonate"])
        bad = lg.CALI.to_numpy() > fc["washout_cali_in"]
        ts = well.t_seis
        self.t0, self.t1 = float(ts[0]), float(ts[-1])
        inside = (tf >= ts[0]) & (tf <= ts[-1])
        self.cover = inside
        self.ln_ai = np.where(inside, np.interp(tf, ts, well_clean_lnai(well, fc["washout_cali_in"])), np.nan)
        self.ln_ai_raw = np.where(inside, np.interp(tf, ts, well.ln_ai), np.nan)
        idx = np.clip(np.searchsorted(ts, tf), 0, len(ts) - 1)
        good = np.flatnonzero(~bad)
        # facies at washouts: nearest valid sample
        fac_ok = fac.copy()
        if bad.any():
            nn = good[np.clip(np.searchsorted(good, np.flatnonzero(bad)), 0, len(good) - 1)]
            fac_ok[bad] = fac[nn]
        self.facies = np.where(inside, fac_ok[idx], -1)
        self.washout = np.where(inside, bad[idx], False)
        self.vsh = np.where(inside, np.interp(tf, ts, vsh), np.nan)
        f = self.facies
        self.ind = {
            "shale": np.where(inside, (f == SHALE).astype(float), np.nan),
            "res_sand": np.where(inside, (f == SAND_RES).astype(float), np.nan),
            "sand": np.where(inside, np.isin(f, [SAND_RES, SAND_TIGHT]).astype(float), np.nan),
        }

    def H(self, names):
        return np.array([self.tops[h] for h in names])

    def member_index(self, tf, members):
        """Member index (0..len-1) on tf within AEB-1..Masajid; -1 elsewhere."""
        bounds = [self.tops[m] for m in members] + [self.tops["Masajid"]]
        k = np.searchsorted(bounds, tf, side="right") - 1
        return np.where((k >= 0) & (k < len(members)), k, -1)
