"""Synthetic benchmark dataset: a layered rift-basin model sampled by 2D lines
and five wells, built to mimic the geometry of the Shushan Basin study
(Alam El Bueib members, Jurassic, Paleozoic below an unconformity).

The model is synthetic. It is designed to exercise every step of the
benchmark, not to reproduce the field values of the manuscript.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import HORIZONS_TEN
from .wavelet import ormsby, rotate
from .sig import gauss_smooth

T0, T1, DT_FINE, DT = 1100.0, 2700.0, 1.0, 4.0
# Reference two-way times (ms) of the ten horizons at the map centre.
REF_TIMES = [1180, 1420, 1510, 1590, 1614, 1674, 1692, 1842, 1932, 2380]
# Unit index k lies between horizon k and k+1; unit 9 is the Paleozoic.
UNIT_SHALE = {-1: 0.55, 0: 0.60, 1: 0.70, 2: 0.40, 3: 0.75, 4: 0.55,
              5: 0.80, 6: 0.45, 7: 0.60, 8: 0.65, 9: 0.40}
CARBONATE_UNITS = {-1: 0.4, 0: 0.35, 8: 0.25}
PICK_ERR_MS = [3, 3, 4, 5, 6, 6, 7, 7, 4, 6]
TIE_SHIFTS_MS = [0, 8, 4, 12, -8]
TD_DRIFT = [0.0, 0.0, 0.025, 0.0, 0.0]   # W3: 2.5% time drift below 1600 ms
WELL_XY = [(5000, 6000), (14000, 5000), (10000, 11000), (4000, 15000), (15000, 15500)]
WELL_NAMES = ["W1", "W2", "W3", "W4", "W5"]


class RandomField:
    """Unit-variance Gaussian random field (random Fourier features)."""

    def __init__(self, rng, lengths, n_modes=300):
        lengths = np.asarray(lengths, float)
        self.k = rng.normal(size=(n_modes, len(lengths))) / lengths
        self.phi = rng.uniform(0, 2 * np.pi, n_modes)
        self.c = np.sqrt(2.0 / n_modes)

    def __call__(self, X):
        X = np.atleast_2d(X)
        return self.c * np.cos(X @ self.k.T + self.phi).sum(-1)


class BasinModel:
    def __init__(self, seed=20261227):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.struct = RandomField(rng, [6000, 6000])
        self.thick = [RandomField(rng, [5000, 5000]) for _ in range(len(REF_TIMES))]
        self.prop = RandomField(rng, [4000, 4000])
        self.fac = RandomField(rng, [1500, 1500, 3.0], n_modes=400)
        self.carb = RandomField(rng, [1500, 1500, 4.0])
        self.poro = RandomField(rng, [1200, 1200, 3.0])
        self.vsh = RandomField(rng, [1500, 1500, 2.0])
        self.t_fine = np.arange(T0, T1, DT_FINE)
        self.t = np.arange(T0, T1, DT)

    # -- geometry ---------------------------------------------------------
    def throw(self, x, y):
        d = (x - 9000.0 - 0.3 * (y - 10000.0)) / 100.0
        return 25.0 * 0.5 * (1 + np.tanh(d))

    def horizons(self, x, y):
        x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
        X = np.c_[x, y]
        H = np.zeros((len(REF_TIMES), len(x)))
        H[0] = REF_TIMES[0] + 30.0 * self.struct(X) + self.throw(x, y)
        for k in range(1, len(REF_TIMES)):
            th = REF_TIMES[k] - REF_TIMES[k - 1]
            H[k] = H[k - 1] + th * (1 + 0.12 * self.thick[k](X))
        return H

    def paleo_phi_mean(self, x, y):
        cx, cy = WELL_XY[2]
        return 0.065 + 0.085 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 3500.0 ** 2))

    # -- one column ---------------------------------------------------------
    def column(self, x, y, t=None):
        """Earth properties at (x, y) on time grid t (true time, ms)."""
        t = self.t_fine if t is None else t
        H = self.horizons(x, y)[:, 0]
        n = len(t)
        k = np.searchsorted(H, t, side="right") - 1          # -1 .. 9
        top = np.where(k >= 0, H[np.clip(k, 0, 9)], T0)
        bot = np.where(k < 9, H[np.clip(k + 1, 0, 9)], T1)
        u = np.clip((t - top) / np.maximum(bot - top, 1), 0, 1)
        refth = np.array([REF_TIMES[min(kk + 1, 9)] - REF_TIMES[max(kk, 0)] if 0 <= kk < 9 else 300.0 for kk in k])
        s = (k + 1) * 1000.0 + np.where(k == 9, t - H[9], u * refth)
        P = np.c_[np.full(n, x), np.full(n, y), s]
        g = self.prop(np.c_[[x], [y]])[0]
        p_sh = np.array([UNIT_SHALE[kk] for kk in k]) + 0.12 * g + 0.08 * np.sin(np.pi * u)
        p_sh = np.clip(p_sh, 0.05, 0.95)
        shale = self.fac(P) < norm.ppf(p_sh)
        pc = np.array([CARBONATE_UNITS.get(kk, 0.0) for kk in k])
        carb = (~shale) & (self.carb(P) < norm.ppf(np.clip(pc, 1e-6, 1 - 1e-6))) & (pc > 0)
        sand = (~shale) & (~carb)
        z = (t - T0) / (T1 - T0)
        phi_mean = np.where(k == 9, self.paleo_phi_mean(x, y), 0.15 - 0.04 * z)
        phi = phi_mean + 0.045 * self.poro(P)
        phi = np.where(carb, 0.06 + 0.025 * self.poro(P), phi)
        phi = np.clip(phi, 0.01, 0.28)
        deep = (k >= 8).astype(float)
        vp_sh = 3500 + 1200 * z + 200 * deep
        rho_sh = 2.40 + 0.22 * z
        vma = np.where(carb, 6300.0, 5600.0)
        rma = np.where(carb, 2.71, 2.65)
        vp = np.where(shale, vp_sh, (1 - phi) ** 2 * vma + phi * 1550.0)
        rho = np.where(shale, rho_sh, (1 - phi) * rma + phi * 1.05)
        phie = np.where(shale, 0.03 + 0.01 * self.poro(P), phi)
        vsh_f = norm.cdf(self.vsh(P))
        vsh = np.where(shale, 0.45 + 0.4 * vsh_f, np.where(carb, 0.02 + 0.10 * vsh_f, 0.03 + 0.17 * vsh_f))
        noise = gauss_smooth(self.rng.normal(0, 0.02, n), 2.0, DT_FINE)
        ln_ai = np.log(vp * rho) + noise
        facies = np.where(shale, 0, np.where(carb, 3, np.where(phi >= 0.10, 1, 2)))
        return dict(t=t, unit=k, u=u, ln_ai=ln_ai, vp=vp * np.exp(noise / 2),
                    rho=rho * np.exp(noise / 2), phi=phi, phie=phie, vsh=vsh,
                    facies=facies, H=H)


def log_time(t, shift, drift):
    """Log (well) time for true time t: bulk shift plus a drift below 1600 ms,
    as where a velocity survey stops above the target and the sonic is used."""
    return t - shift - drift * np.clip(t - 1600.0, 0, None)


def _well_logs(col, rng, shift, td_ms, drift=0.0):
    t = col["t"]
    m = t < td_ms
    fac, vsh, phi = col["facies"][m], col["vsh"][m], col["phie"][m]
    rho, vp = col["rho"][m].copy(), col["vp"][m]
    n = m.sum()
    igr = np.log2(vsh / 0.33 + 1) / 2
    gr = 20 + igr * 130 + rng.normal(0, 3, n)
    nphi = np.where(fac == 0, 0.28 + 0.1 * rng.random(n), np.where(fac == 3, phi + 0.04, phi)) + rng.normal(0, 0.01, n)
    pef = np.where(fac == 0, 3.1, np.where(fac == 3, 5.0, 1.8)) + rng.normal(0, 0.15, n)
    cali = 8.5 + np.abs(rng.normal(0, 0.1, n))
    shale_idx = np.flatnonzero(fac == 0)
    for _ in range(3):  # washouts in shale
        if len(shale_idx) == 0:
            break
        c = rng.choice(shale_idx); L = rng.integers(3, 9)
        sl = slice(max(c - L // 2, 0), min(c + L // 2 + 1, n))
        cali[sl] = 11 + 2 * rng.random(); rho[sl] -= 0.15
    rhob = rho + rng.normal(0, 0.01, n)
    dt_us = 304800.0 / vp
    z = 1250.0 + np.cumsum(vp * DT_FINE / 2000.0)
    return pd.DataFrame(dict(TWT_ms=log_time(t[m], shift, drift), MD_m=np.round(z, 2), GR=gr, RHOB=rhob,
                             NPHI=nphi, PEF=pef, DT=dt_us, CALI=cali, PHIE=phi))


def generate(outdir, seed=20261227, n_lines=10, n_traces=100, trace_spacing=50.0,
             wavelet_phase=130.0, signal_rms=30000.0, noise_std=4000.0):
    """Write the synthetic dataset to outdir. Returns a dict of metadata."""
    model = BasinModel(seed)
    rng = np.random.default_rng(seed + 1)
    os.makedirs(os.path.join(outdir, "wells"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "seismic"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "truth"), exist_ok=True)

    # line geometry: the first five lines pass through the wells
    lx = np.zeros((n_lines, n_traces)); ly = np.zeros((n_lines, n_traces))
    header = []
    for i in range(n_lines):
        az = rng.uniform(0, np.pi)
        if i < len(WELL_XY):
            itr = int(rng.integers(int(0.3 * n_traces), int(0.7 * n_traces)))
            off = rng.uniform(0, 150)
            cx, cy = WELL_XY[i]
            cx += off * np.cos(az + np.pi / 2); cy += off * np.sin(az + np.pi / 2)
            s = (np.arange(n_traces) - itr) * trace_spacing
        else:
            cx, cy = rng.uniform(4000, 16000, 2)
            s = (np.arange(n_traces) - n_traces / 2) * trace_spacing
        lx[i] = cx + s * np.cos(az); ly[i] = cy + s * np.sin(az)
    names = [f"L{i + 1:02d}" for i in range(n_lines)]

    # true wavelet at 1 ms
    w_true = rotate(ormsby((4, 8, 25, 32), DT_FINE, 200), wavelet_phase)
    t4 = model.t
    nt = len(t4)
    data = np.zeros((n_lines, n_traces, nt), np.float32)
    true_lnai = np.zeros((n_lines, n_traces, nt), np.float32)
    true_H = np.zeros((n_lines, len(REF_TIMES), n_traces))
    raw = np.zeros((n_lines, n_traces, nt))
    for i in range(n_lines):
        for j in range(n_traces):
            col = model.column(lx[i, j], ly[i, j])
            r = np.r_[0.5 * np.diff(col["ln_ai"]), 0.0]
            syn = np.convolve(r, w_true, mode="same")
            raw[i, j] = syn[::int(DT / DT_FINE)]
            true_lnai[i, j] = gauss_smooth(col["ln_ai"], 1.5, DT_FINE)[::int(DT / DT_FINE)]
            true_H[i, :, j] = col["H"]
    scale = signal_rms / raw.std()
    white = rng.normal(0, noise_std / np.sqrt(2), raw.shape)
    corr = gauss_smooth(rng.normal(0, 1, raw.shape), 3.0, DT, axis=-1)
    corr *= (noise_std / np.sqrt(2)) / corr.std()
    data[:] = raw * scale + white + corr

    # interpreted horizons = truth + smooth pick error
    interp = np.zeros_like(true_H)
    for i in range(n_lines):
        for k in range(len(REF_TIMES)):
            e = gauss_smooth(rng.normal(0, 1, n_traces), 8, 1.0)
            e = e / max(e.std(), 1e-9) * PICK_ERR_MS[k] + rng.normal(0, PICK_ERR_MS[k] / 2)
            interp[i, k] = true_H[i, k] + e
    np.savez_compressed(os.path.join(outdir, "seismic", "lines.npz"), names=np.array(names),
                        x=lx, y=ly, t_ms=t4, data=data)
    np.savez_compressed(os.path.join(outdir, "seismic", "horizons_interpreted.npz"),
                        names=np.array(HORIZONS_TEN), lines=np.array(names), times_ms=interp)

    # wells
    tops = []
    for w, (name, (x, y)) in enumerate(zip(WELL_NAMES, WELL_XY)):
        col = model.column(x, y)
        td = min(col["H"][9] + rng.uniform(100, 170) + (90 if w == 2 else 0), T1 - 4)
        logs = _well_logs(col, rng, TIE_SHIFTS_MS[w], td, TD_DRIFT[w])
        logs.to_csv(os.path.join(outdir, "wells", f"{name}.csv"), index=False, float_format="%.4f")
        d = np.hypot(lx[w] - x, ly[w] - y)
        itr = int(np.argmin(d))
        header.append(dict(well=name, x=x, y=y, line=names[w], trace=itr,
                           offset_m=round(float(d[itr]), 1), td_twt_ms=round(float(logs.TWT_ms.iloc[-1]), 1)))
        for hname, ht in zip(HORIZONS_TEN, col["H"]):
            md = np.interp(ht, col["t"], 1250.0 + np.cumsum(col["vp"] * DT_FINE / 2000.0))
            tops.append(dict(well=name, horizon=hname, TWT_ms=round(float(log_time(ht, TIE_SHIFTS_MS[w], TD_DRIFT[w])), 2), MD_m=round(md, 2)))
    pd.DataFrame(header).to_csv(os.path.join(outdir, "wells", "well_header.csv"), index=False)
    pd.DataFrame(tops).to_csv(os.path.join(outdir, "wells", "tops.csv"), index=False)
    np.savez_compressed(os.path.join(outdir, "truth", "truth.npz"), wavelet_1ms=w_true,
                        wavelet_phase_deg=wavelet_phase, tie_shifts_ms=np.array(TIE_SHIFTS_MS), td_drift=np.array(TD_DRIFT),
                        horizons_true_ms=true_H, ln_ai_4ms=true_lnai, amplitude_scale=scale)
    meta = dict(seed=seed, n_lines=n_lines, n_traces=n_traces, trace_spacing_m=trace_spacing,
                dt_seismic_ms=DT, dt_log_ms=DT_FINE, window_ms=[T0, T1], wavelet="Ormsby 4-8-25-32 Hz",
                wavelet_phase_deg=wavelet_phase, signal_rms=signal_rms, noise_std=noise_std,
                tie_shifts_ms=TIE_SHIFTS_MS, td_drift=TD_DRIFT, wells=WELL_NAMES)
    with open(os.path.join(outdir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta
