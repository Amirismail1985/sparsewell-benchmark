"""Well ties with a surrogate chance level (Section 4.3, Algorithm 1 step 1)."""
import numpy as np
from scipy.signal import fftconvolve

from .sig import pearson, phase_randomise
from .wavelet import amplitude_spectrum, smooth_spectrum, zero_phase_from_spectrum, rotate


def reflectivity(ln_ai):
    return np.r_[0.5 * np.diff(ln_ai), 0.0]


def wavelet_from_traces(traces, t, window, dt_fine=1.0, length_ms=200):
    """Zero-phase wavelet from the amplitude spectrum of traces in a time window."""
    m = (t >= window[0]) & (t <= window[1])
    f, A = amplitude_spectrum(np.atleast_2d(traces)[:, m], t[1] - t[0])
    A = smooth_spectrum(A, 5)
    return zero_phase_from_spectrum(f, A, dt_fine, length_ms), (f, A)


def synthetic(ln_ai, wavelet):
    return fftconvolve(reflectivity(ln_ai), wavelet, mode="same")


def _windows_mask(t, windows):
    return [(t >= a) & (t <= b) for a, b in windows]


def tie_scan(t_log, syn, t_seis, trace, windows, shifts):
    """Best common shift over the union of windows; correlation in each window.

    syn is the synthetic on the log time axis t_log. For shift s the synthetic
    is compared at seismic time T with syn(T - s).
    """
    masks = _windows_mask(t_seis, windows)
    union = np.any(masks, axis=0) & (t_seis >= t_log[0]) & (t_seis <= t_log[-1])
    best = (-np.inf, 0.0)
    for s in shifts:
        y = np.interp(t_seis - s, t_log, syn, left=np.nan, right=np.nan)
        c = pearson(y[union], trace[union])
        if np.isfinite(c) and c > best[0]:
            best = (c, s)
    s = best[1]
    y = np.interp(t_seis - s, t_log, syn, left=np.nan, right=np.nan)
    per = [pearson(y[m], trace[m]) for m in masks]
    return s, best[0], per, y


def tie_well(t_log, ln_ai, t_seis, trace, w0, phase, windows, shifts):
    w = rotate(w0, phase)
    syn = synthetic(ln_ai, w)
    s, cu, per, y = tie_scan(t_log, syn, t_seis, trace, windows, shifts)
    m = np.isfinite(y) & np.any(_windows_mask(t_seis, windows[-1:]), axis=0)
    scale = float(np.dot(y[m], trace[m]) / np.dot(y[m], y[m]))
    return dict(shift=s, corr_union=cu, corr=per, scale=scale, synthetic=y)


def chance_level(t_log, ln_ai, t_seis, trace, w0, phase, windows, shifts, rng, n=400, q=95):
    """q-th percentile of tie correlations with phase-randomised reflectivity,
    repeating the same search over time shifts (Theiler et al., 1992)."""
    w = rotate(w0, phase)
    r = reflectivity(ln_ai)
    out = np.zeros((n, len(windows)))
    for i in range(n):
        rs = phase_randomise(r, rng)
        syn = fftconvolve(rs, w, mode="same")
        _, _, per, _ = tie_scan(t_log, syn, t_seis, trace, windows, shifts)
        out[i] = per
    return np.nanpercentile(out, q, axis=0)


def status(corr, chance):
    """Shallow and target windows: (shallow status, target status)."""
    sh = "Tied" if corr[0] > chance[0] else "Not tied"
    if corr[1] > chance[1]:
        tg = "Tied" if corr[0] > chance[0] else "Provisional"
    else:
        tg = "Not tied"
    return sh, tg


def tie_all(ds, cfg, rng):
    """Common phase rotation for all wells and one time shift per well."""
    c = cfg["well_tie"]
    shifts = np.arange(-c["max_shift_ms"], c["max_shift_ms"] + 1e-9, c["shift_step_ms"])
    phases = np.arange(0, 360, c["phase_step_deg"])
    res = {}
    prep = []
    for w in ds.wells:
        tr = ds.data[w.line, w.trace]
        nb = ds.data[w.line, max(w.trace - 5, 0): w.trace + 6]
        td = w.logs["TWT_ms"].iloc[-1]
        win = [tuple(c["shallow_window_ms"]), (c["target_window_ms"][0], min(c["target_window_ms"][1], td - 10))]
        w0, _ = wavelet_from_traces(nb, ds.t, (win[0][0], win[1][1]))
        prep.append((w, tr, win, w0))
    score = []
    for ph in phases:
        score.append(np.mean([tie_well(w.logs.TWT_ms.to_numpy(), w.ln_ai, ds.t, tr, w0, ph, win, shifts)["corr_union"]
                              for w, tr, win, w0 in prep]))
    phase = float(phases[int(np.argmax(score))])
    for w, tr, win, w0 in prep:
        r = tie_well(w.logs.TWT_ms.to_numpy(), w.ln_ai, ds.t, tr, w0, phase, win, shifts)
        ch = chance_level(w.logs.TWT_ms.to_numpy(), w.ln_ai, ds.t, tr, w0, phase, win, shifts, rng,
                          n=c["n_surrogates"], q=c["chance_percentile"])
        r.update(chance=list(map(float, ch)), windows=win, status=status(r["corr"], ch), wavelet=w0)
        res[w.name] = r
    return phase, np.array(score), res
