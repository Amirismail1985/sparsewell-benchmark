"""Closed-form Bayesian linearised post-stack inversion (Eqs. 3-4;
Buland and Omre, 2003) with scenario-based input uncertainty."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky

from .wavelet import conv_matrix, zero_phase_from_spectrum, rotate


def diff_operator(n):
    """0.5 * first difference: r_i = 0.5 (m_{i+1} - m_i), r_{n-1} = 0."""
    D = np.zeros((n, n))
    i = np.arange(n - 1)
    D[i, i] = -0.5; D[i, i + 1] = 0.5
    return D


def prior_cov(n, dt, sd, corr_ms):
    tau = np.arange(n) * dt
    lag = np.abs(tau[:, None] - tau[None, :])
    return sd ** 2 * np.exp(-lag / corr_ms)


def noise_cov(n, dt, sd, white_frac=0.5, corr_ms=12.0):
    tau = np.arange(n) * dt
    lag = np.abs(tau[:, None] - tau[None, :])
    return sd ** 2 * (white_frac * np.eye(n) + (1 - white_frac) * np.exp(-0.5 * (lag / corr_ms) ** 2))


class Operator:
    """Posterior operator for one scenario on a trace of n samples."""

    def __init__(self, wavelet, n, dt, prior_sd, prior_corr, noise_sd, white_frac=0.5, noise_corr=12.0):
        self.n = n
        self.G = conv_matrix(wavelet, n) @ diff_operator(n)
        Cm = prior_cov(n, dt, prior_sd, prior_corr)
        self.Ce = noise_cov(n, dt, noise_sd, white_frac, noise_corr)
        GCm = self.G @ Cm
        S = GCm @ self.G.T + self.Ce
        cf = cho_factor(S)
        self.K = cho_solve(cf, GCm).T                     # Cm G^T S^-1
        Cpost = Cm - self.K @ GCm
        self.post_var = np.clip(np.diag(Cpost), 1e-12, None)
        self._Cpost = Cpost
        self._Le = None

    def mean(self, d, m0):
        """Posterior mean for data d and prior mean m0 (rows = traces)."""
        return m0 + (d - m0 @ self.G.T) @ self.K.T

    def forward(self, m):
        return m @ self.G.T

    def noise(self, rng, size):
        if self._Le is None:
            self._Le = cholesky(self.Ce + 1e-9 * np.eye(self.n), lower=True)
        return rng.normal(size=(size, self.n)) @ self._Le.T

    def sample(self, mu, rng, size):
        L = cholesky(self._Cpost + 1e-10 * np.eye(self.n), lower=True)
        return mu + rng.normal(size=(size, self.n)) @ L.T


def scenario_wavelet(spectrum, sc, dt, amp_scale, length_ms=200):
    f, A = spectrum
    w = zero_phase_from_spectrum(f, A, dt, length_ms)
    return rotate(w, sc["phase"]) * amp_scale * sc["amp"]


def make_operator(sc, spectra, n, dt, amp_scale, cfg):
    c = cfg["scenarios"]
    w = scenario_wavelet(spectra[sc["line"]], sc, dt, amp_scale, cfg["inversion"]["wavelet_length_ms"])
    return Operator(w, n, dt, sc["prior_sd"], sc["prior_corr"], sc["noise_sd"],
                    c["noise_white_frac"], c["noise_corr_ms"])


class Accumulator:
    """Running mean, between-scenario variance and mean within-scenario variance."""

    def __init__(self):
        self.n = 0; self.mean = 0.0; self.m2 = 0.0; self.within = 0.0

    def add(self, mu, var):
        self.n += 1
        d = mu - self.mean
        self.mean = self.mean + d / self.n
        self.m2 = self.m2 + d * (mu - self.mean)
        self.within = self.within + (var - self.within) / self.n

    @property
    def between_var(self):
        return self.m2 / max(self.n - 1, 1)

    @property
    def total_var(self):
        return self.between_var + self.within
