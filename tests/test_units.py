import numpy as np
from swbench.facies import larionov_older, gamma_ray_index, auc
from swbench.wavelet import conv_matrix, ormsby, rotate
from swbench.sig import phase_randomise, spearman_test
from swbench.inversion import Operator
from swbench.lfm import strat_map
from swbench.knn import KNN


def test_larionov_endpoints():
    assert np.isclose(larionov_older(0.0), 0.0)
    assert np.isclose(larionov_older(1.0), 0.99)
    assert np.isclose(larionov_older(0.5), 0.33)


def test_gamma_ray_index_range():
    gr = np.linspace(10, 150, 500)
    igr = gamma_ray_index(gr)
    assert igr.min() == 0 and igr.max() == 1


def test_auc_direction():
    v = np.r_[np.zeros(50), np.ones(50)]
    lab = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    assert auc(v, lab) == 1.0       # positives have the lower value


def test_conv_matrix_matches_numpy():
    w = ormsby((4, 8, 25, 32), 4.0)
    r = np.random.default_rng(0).normal(size=120)
    assert np.allclose(conv_matrix(w, 120) @ r, np.convolve(r, w, "same"))


def test_rotation_by_360_is_identity():
    w = ormsby((4, 8, 25, 32), 1.0)
    assert np.allclose(rotate(w, 360.0), w, atol=1e-9)


def test_surrogate_keeps_amplitude_spectrum():
    x = np.random.default_rng(1).normal(size=256)
    s = phase_randomise(x, np.random.default_rng(2))
    assert np.allclose(np.abs(np.fft.rfft(x - x.mean())), np.abs(np.fft.rfft(s - s.mean())))
    assert not np.allclose(x, s)


def test_spearman_effective_n():
    rng = np.random.default_rng(3)
    a = np.cumsum(rng.normal(size=300))
    rho, p, neff = spearman_test(a, a + rng.normal(0, 5, 300))
    assert rho > 0.5 and neff < 300


def test_inversion_recovers_band_limited_model():
    rng = np.random.default_rng(4)
    n, dt = 300, 4.0
    m_true = 9.0 + np.convolve(rng.normal(0, 0.05, n), np.ones(5) / 5, "same")
    w = rotate(ormsby((4, 8, 25, 32), dt), 30) * 4e5
    op = Operator(w, n, dt, prior_sd=0.1, prior_corr=8, noise_sd=200.0)
    d = op.forward(m_true[None])[0] + rng.normal(0, 200, n)
    m0 = np.full(n, m_true.mean())
    mu = op.mean(d[None], m0[None])[0]
    from swbench.sig import bandpass
    a, b = bandpass(mu, dt, (6, 30)), bandpass(m_true, dt, (6, 30))
    assert np.corrcoef(a[20:-20], b[20:-20])[0, 1] > 0.85
    assert np.all(op.post_var > 0) and np.all(op.post_var <= 0.1 ** 2 + 1e-12)


def test_strat_map_identity_and_stretch():
    T = np.array([90.0, 100, 150, 200, 210])
    assert np.allclose(strat_map(T, [100, 200], [100, 200]), T)
    assert np.allclose(strat_map(T, [100, 200], [100, 300]), [90, 100, 200, 300, 310])


def test_knn_regression_and_position_only():
    rng = np.random.default_rng(5)
    X = np.c_[rng.normal(size=2000), rng.uniform(size=2000)]
    y = (X[:, 0] > 0).astype(float)
    k = KNN(X, y, k=50)
    p, _ = k.regress(np.array([[2.0, 0.5], [-2.0, 0.5]]))
    assert p[0] > 0.9 and p[1] < 0.1
    k2 = KNN(X, y, k=50, use_impedance=False)
    p2, _ = k2.regress(np.array([[2.0, 0.5]]))
    assert 0.3 < p2[0] < 0.7
