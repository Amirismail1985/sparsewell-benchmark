"""k-nearest-neighbour regression and classification on inverted impedance
and relative position (Section 4.5; Altman, 1992)."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


class KNN:
    def __init__(self, X, y, k=150, position_weight=1.0, use_impedance=True):
        """X columns: [inverted ln AI, relative position]."""
        X = np.asarray(X, float)
        self.cols = [0, 1] if use_impedance else [1]
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-12
        self.w = np.array([1.0, position_weight])
        self.y = np.asarray(y)
        self.k = min(k, len(self.y))
        self.nn = NearestNeighbors(n_neighbors=self.k, algorithm="kd_tree").fit(self._f(X))

    def _f(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd * self.w
        return Z[:, self.cols]

    def neighbours(self, X):
        return self.nn.kneighbors(self._f(X), return_distance=False)

    def regress(self, X):
        idx = self.neighbours(X)
        v = self.y[idx]
        return v.mean(1), v

    def classify(self, X, n_classes):
        idx = self.neighbours(X)
        v = self.y[idx].astype(int)
        counts = np.stack([(v == c).sum(1) for c in range(n_classes)], 1)
        return counts.argmax(1), counts / self.k
