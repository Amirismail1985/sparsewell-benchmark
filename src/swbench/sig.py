"""Signal utilities: filters, smoothing, surrogates, correlation statistics."""
import numpy as np
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d


def butter_filter(x, dt_ms, low=None, high=None, order=4, axis=-1):
    """Zero-phase Butterworth filter. low/high in Hz (None = open)."""
    fs = 1000.0 / dt_ms
    nyq = fs / 2.0
    if low and high:
        sos = signal.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    elif high:
        sos = signal.butter(order, high / nyq, btype="low", output="sos")
    elif low:
        sos = signal.butter(order, low / nyq, btype="high", output="sos")
    else:
        return np.asarray(x, float).copy()
    x = np.asarray(x, float)
    padlen = min(3 * (2 * len(sos) + 1) * 4, x.shape[axis] - 1)
    return signal.sosfiltfilt(sos, x, axis=axis, padtype="even", padlen=padlen)


def bandpass(x, dt_ms, band, order=4, axis=-1):
    lo, hi = band
    return butter_filter(x, dt_ms, low=lo if lo > 0 else None, high=hi, order=order, axis=axis)


def gauss_smooth(x, sigma_ms, dt_ms, axis=-1):
    return gaussian_filter1d(np.asarray(x, float), sigma_ms / dt_ms, axis=axis, mode="nearest")


def phase_randomise(x, rng):
    """Phase-randomised surrogate with the same amplitude spectrum (Theiler et al., 1992)."""
    x = np.asarray(x, float)
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n) + x.mean()


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def lag1(x):
    x = np.asarray(x, float) - np.nanmean(x)
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x)) if np.sum(x * x) > 0 else 0.0


def effective_n(a, b):
    """Effective sample size for correlated series (Bretherton et al., 1999)."""
    r1, r2 = lag1(a), lag1(b)
    n = len(a)
    neff = n * (1 - r1 * r2) / (1 + r1 * r2)
    return float(np.clip(neff, 3, n))


def spearman_test(a, b):
    """Spearman rank correlation with a t-test on the effective sample size.

    Returns (rho, p, n_eff). Default significance test of the package; the
    manuscript leaves the test to be named by the authors (Section 4.6).
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 5:
        return np.nan, np.nan, np.nan
    rho = stats.spearmanr(a, b).statistic
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    neff = effective_n(ra, rb)
    t = rho * np.sqrt(max(neff - 2, 1) / max(1 - rho ** 2, 1e-12))
    p = 2 * stats.t.sf(abs(t), max(neff - 2, 1))
    return float(rho), float(p), neff


def surrogate_chance_level(pred, obs, rng, n=400, q=95):
    """Chance level for a correlation: q-th percentile of corr(surrogate(pred), obs)."""
    vals = np.array([pearson(phase_randomise(pred, rng), obs) for _ in range(n)])
    return float(np.nanpercentile(vals, q))
