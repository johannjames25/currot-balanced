"""
Estimators of J(pi, c), the agent's expected discounted return in context c, fitted on the
episodes stored in B+ and B-. CURROT never sees the true J; every constraint check uses these.

  NadarayaWatson   what the authors' improved (main-branch) code uses; a C++ extension there.
  GaussianProcess  what the paper describes (icml branch, gpytorch). Re-done in NumPy with the
                   same recipe: zero mean, scaled RBF kernel, 5 Adam steps per refit, warm-started.
Both expose fit(x, y) and predict(query) for query of shape (..., d).
"""
import numpy as np


class NadarayaWatson:
    """A smoothed average of nearby returns:  J(c) = sum_i w_i R_i / sum_i w_i,
    w_i = exp(-||c - c_i||^2 / 2h^2).

    Like the authors' C++ code, only points within 3h count, at most half of the training
    points are used per query (a random subset), and a query with nobody inside 3h falls
    back to its 10 nearest points instead of returning nonsense.
    """

    def __init__(self, bandwidth, rng, radius_scale=3.0, n_fallback=10):
        self.h = float(bandwidth)
        self.r2 = (radius_scale * self.h) ** 2
        self.n_fallback = n_fallback
        self.rng = rng

    def fit(self, x, y):
        self.x, self.y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.n_max = max(1, int(0.5 * len(self.x)))
        return self

    def predict(self, query, chunk=2048):
        q = np.asarray(query, dtype=np.float64)
        flat = q.reshape(-1, q.shape[-1])
        out = np.empty(len(flat))
        k = min(self.n_fallback, len(self.x))
        for s in range(0, len(flat), chunk):
            d2 = np.sum((flat[s:s + chunk, None, :] - self.x[None]) ** 2, axis=-1)
            use = d2 <= self.r2
            # Cap the neighbours at n_max by keeping a random subset (the C++ reservoir sampling).
            crowded = use.sum(axis=-1) > self.n_max
            if crowded.any():
                keys = np.where(use[crowded], self.rng.random(use[crowded].shape), np.inf)
                cut = np.partition(keys, self.n_max - 1, axis=-1)[:, self.n_max - 1:self.n_max]
                use[crowded] = keys <= cut
            lonely = ~use.any(axis=-1)
            if lonely.any():
                nearest = np.argpartition(d2[lonely], k - 1, axis=-1)[:, :k]
                fallback = np.zeros((lonely.sum(), len(self.x)), dtype=bool)
                np.put_along_axis(fallback, nearest, True, axis=-1)
                use[lonely] = fallback
            logw = np.where(use, -d2 / (2 * self.h ** 2), -np.inf)
            w = np.exp(logw - logw.max(axis=-1, keepdims=True))   # log-space for stability
            out[s:s + chunk] = (w @ self.y) / w.sum(axis=-1)
        return out.reshape(q.shape[:-1])


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class GaussianProcess:
    """Zero-mean GP with kernel  s * exp(-||c - c'||^2 / 2l^2)  plus noise, like gpytorch's
    ExactGP + ScaleKernel(RBFKernel) + GaussianLikelihood that the icml branch uses.

    Every refit takes 5 Adam steps (lr 0.1, a fresh optimiser each time) on the exact marginal
    likelihood divided by n, starting from the previous hyperparameters. Zero mean matters:
    far away from any data the prediction drops to 0, i.e. "unexplored = not mastered".
    """

    def __init__(self, n_steps=5, lr=0.1):
        self.raw = np.zeros(3)          # raw lengthscale, raw outputscale, raw noise (softplus'd)
        self.n_steps, self.lr = n_steps, lr

    def _params(self, raw):
        l, s, noise = _softplus(raw)
        return l, s, noise + 1e-4       # gpytorch keeps the noise above 1e-4

    def _nll_and_grad(self, raw):
        l, s, noise = self._params(raw)
        n = len(self.x)
        rbf = np.exp(-self.d2 / (2 * l * l))
        K = s * rbf + noise * np.eye(n)
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        nll = 0.5 * self.y @ alpha + np.sum(np.log(np.diag(L))) + 0.5 * n * np.log(2 * np.pi)
        Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
        W = Kinv - np.outer(alpha, alpha)          # d nll = 0.5 tr(W dK)
        dK = [s * rbf * self.d2 / l ** 3, rbf, np.eye(n)]
        grad = np.array([0.5 * np.sum(W * g) for g in dK]) * _sigmoid(raw)
        return nll / n, grad / n

    def fit(self, x, y):
        self.x, self.y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.d2 = np.sum((self.x[:, None] - self.x[None]) ** 2, axis=-1)
        m = v = np.zeros(3)
        for t in range(1, self.n_steps + 1):       # torch-style Adam
            _, g = self._nll_and_grad(self.raw)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            self.raw = self.raw - self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        l, s, noise = self._params(self.raw)
        K = s * np.exp(-self.d2 / (2 * l * l)) + noise * np.eye(len(self.x))
        self.alpha = np.linalg.solve(K, self.y)
        self.l, self.s = l, s
        return self

    def predict(self, query, chunk=4096):
        q = np.asarray(query, dtype=np.float64)
        flat = q.reshape(-1, q.shape[-1])
        out = np.empty(len(flat))
        for i in range(0, len(flat), chunk):
            d2 = np.sum((flat[i:i + chunk, None] - self.x[None]) ** 2, axis=-1)
            out[i:i + chunk] = self.s * np.exp(-d2 / (2 * self.l ** 2)) @ self.alpha
        return out.reshape(q.shape[:-1])
