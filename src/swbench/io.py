"""Loading the benchmark dataset (synthetic or user-supplied in the same format).

Format (see data/synthetic/README.md):
  wells/well_header.csv   well, x, y, line, trace, offset_m, td_twt_ms
  wells/tops.csv          well, horizon, TWT_ms (log time), MD_m
  wells/<well>.csv        TWT_ms (log time, 1 ms), MD_m, GR, RHOB, NPHI, PEF, DT, CALI, PHIE
  seismic/lines.npz       names, x, y (n_lines, n_traces), t_ms (n_t), data (n_lines, n_traces, n_t)
  seismic/horizons_interpreted.npz  names (horizons), lines, times_ms (n_lines, n_horizons, n_traces)
"""
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Well:
    name: str
    x: float
    y: float
    line: int
    trace: int
    logs: pd.DataFrame
    tops: dict                      # horizon -> log time (ms)
    shift_ms: float = 0.0           # log time + shift = seismic time (from the tie)

    @property
    def t_seis(self):
        return self.logs["TWT_ms"].to_numpy() + self.shift_ms

    def top_seis(self, h):
        return self.tops[h] + self.shift_ms

    @property
    def ln_ai(self):
        """ln of acoustic impedance from density and sonic (g/cc * m/s)."""
        vp = 304800.0 / self.logs["DT"].to_numpy()
        return np.log(self.logs["RHOB"].to_numpy() * vp)


@dataclass
class Dataset:
    wells: list
    line_names: list
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    data: np.ndarray
    horizon_names: list
    horizons: np.ndarray             # (n_lines, n_horizons, n_traces)
    root: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def dt(self):
        return float(self.t[1] - self.t[0])

    def well(self, name):
        return next(w for w in self.wells if w.name == name)

    def horizon_index(self, names):
        return [self.horizon_names.index(h) for h in names]


def load(root):
    hdr = pd.read_csv(os.path.join(root, "wells", "well_header.csv"))
    tops = pd.read_csv(os.path.join(root, "wells", "tops.csv"))
    L = np.load(os.path.join(root, "seismic", "lines.npz"))
    Hz = np.load(os.path.join(root, "seismic", "horizons_interpreted.npz"))
    names = [str(s) for s in L["names"]]
    wells = []
    for _, r in hdr.iterrows():
        logs = pd.read_csv(os.path.join(root, "wells", f"{r.well}.csv"))
        tp = tops[tops.well == r.well]
        wells.append(Well(r.well, float(r.x), float(r.y), names.index(r.line), int(r.trace), logs,
                          dict(zip(tp.horizon, tp.TWT_ms.astype(float)))))
    return Dataset(wells, names, L["x"], L["y"], L["t_ms"].astype(float), L["data"].astype(float),
                   [str(s) for s in Hz["names"]], Hz["times_ms"].astype(float), root)
