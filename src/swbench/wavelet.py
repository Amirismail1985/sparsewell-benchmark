"""Wavelets: estimation from trace spectra, phase rotation, convolution."""
import numpy as np
from scipy.signal import hilbert


def ormsby(f, dt_ms, length_ms=200):
    f1, f2, f3, f4 = f
    t = np.arange(-length_ms / 2, length_ms / 2 + dt_ms / 2, dt_ms) / 1000.0

    def g(fq):
        return (np.pi * fq) ** 2 * np.sinc(fq * t) ** 2
    w = (g(f4) / (f4 - f3) - g(f3) / (f4 - f3)) - (g(f2) / (f2 - f1) - g(f1) / (f2 - f1))
    return w / np.abs(w).max()


def rotate(w, phase_deg):
    """Constant phase rotation: w cos(phi) - H{w} sin(phi)."""
    ph = np.deg2rad(phase_deg)
    return np.real(w) * np.cos(ph) - np.imag(hilbert(w)) * np.sin(ph)


def amplitude_spectrum(traces, dt_ms, nfft=512, taper=True):
    """Average amplitude spectrum of traces (n_traces x n_samples)."""
    tr = np.atleast_2d(np.asarray(traces, float))
    if taper:
        tr = tr * np.hanning(tr.shape[1])
    A = np.abs(np.fft.rfft(tr, n=nfft, axis=1)).mean(0)
    f = np.fft.rfftfreq(nfft, dt_ms / 1000.0)
    return f, A


def smooth_spectrum(A, width=5):
    k = np.ones(width) / width
    return np.convolve(np.pad(A, width, mode="edge"), k, mode="same")[width:-width]


def zero_phase_from_spectrum(f, A, dt_ms, length_ms=200):
    """Zero-phase wavelet with amplitude spectrum A(f) on a grid of dt_ms."""
    n = int(round(length_ms / dt_ms)) + 1
    nfft = 4096
    fq = np.fft.rfftfreq(nfft, dt_ms / 1000.0)
    Ai = np.interp(fq, f, A, left=0.0, right=0.0)
    w = np.fft.irfft(Ai, nfft)
    w = np.roll(w, n // 2)[:n]
    w = w * np.hanning(n)
    return w / np.abs(w).max()


def conv_matrix(w, n):
    """n x n matrix W with W @ r == np.convolve(r, w, 'same') for odd-length w."""
    w = np.asarray(w, float)
    h = len(w) // 2
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    k = i + h - j
    W = np.zeros((n, n))
    ok = (k >= 0) & (k < len(w))
    W[ok] = w[k[ok]]
    return W


def convolve_same(r, w):
    return np.convolve(r, w, mode="same")
