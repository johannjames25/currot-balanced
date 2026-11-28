"""
SPRL / self-paced RL (paper Eq. 3), the KL-based method CURROT replaces:

    min_p KL(p || mu)   s.t.   E_p[J(pi, c)] >= delta   (only the AVERAGE must be good)
                               KL(q || p) <= 0.25       (trust region to the old p = q)

p is ONE Gaussian N(m, L L^T), so it can only ever sit on one gate. A port of the authors'
SelfPacedTeacherV2: importance-sampled performance, sample-based KL to mu, a floor on the std
while p is still far from mu (App. E.1), SciPy's trust-constr, and their acceptance rules.
Gradients are worked out by hand (no torch) and were checked against finite differences.
"""
import warnings
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint, Bounds

from .base import Teacher


class GaussianParams:
    """Flat parameter vector x = [mean (d), log of L's diagonal (d), L's lower off-diagonal]."""

    def __init__(self, dim):
        self.d = dim
        self.il = np.tril_indices(dim, -1)

    def flatten(self, mean, cov):
        L = np.linalg.cholesky(cov)
        return np.concatenate([mean, np.log(np.diag(L)), L[self.il]])

    def unpack(self, x):
        d = self.d
        L = np.diag(np.exp(x[d:2 * d]))
        L[self.il] = x[2 * d:]
        return x[:d], L

    def _chain(self, G, L):
        """Turn a gradient with respect to the matrix L into one with respect to x's L-part."""
        return np.concatenate([np.diag(G) * np.diag(L), G[self.il]])

    def log_pdf(self, x, c, grad=False):
        m, L = self.unpack(x)
        r = c - m
        z = np.linalg.solve(L, r.T).T
        lp = -0.5 * np.sum(z * z, -1) - np.sum(np.log(np.diag(L))) - 0.5 * self.d * np.log(2 * np.pi)
        if not grad:
            return lp
        Linv_T = np.linalg.inv(L).T
        gm = z @ Linv_T.T                                     # Sigma^-1 (c - m), per sample
        # d logp / dL = L^-T (z z^T - I), keep the lower triangle
        GL = np.einsum("ij,njk->nik", Linv_T, z[:, :, None] * z[:, None, :] - np.eye(self.d))
        diag = np.arange(self.d)
        gL = np.concatenate([GL[:, diag, diag] * np.diag(L), GL[:, self.il[0], self.il[1]]], axis=1)
        return lp, np.concatenate([gm, gL], axis=1)

    def kl(self, x_old, x, grad=False):
        """KL(old || new) between two Gaussians, with the gradient for the new one."""
        mo, Lo = self.unpack(x_old)
        mn, Ln = self.unpack(x)
        Ln_inv = np.linalg.inv(Ln)
        A = Ln_inv @ Lo
        u = Ln_inv @ (mn - mo)
        val = 0.5 * (np.sum(A * A) + u @ u - self.d) + np.sum(np.log(np.diag(Ln))) - np.sum(np.log(np.diag(Lo)))
        if not grad:
            return val
        G = np.tril(Ln_inv.T @ (np.eye(self.d) - A @ A.T - np.outer(u, u)))
        return val, np.concatenate([Ln_inv.T @ u, self._chain(G, Ln)])

    def sample(self, x, n, rng):
        m, L = self.unpack(x)
        return m + rng.standard_normal((n, self.d)) @ L.T


class SPRL(Teacher):
    def __init__(self, task, cfg, rng):
        super().__init__(task, cfg.ep_per_update, rng)
        self.cfg = cfg
        self.g = GaussianParams(self.space.dim)
        self.x = self.g.flatten(np.array(task.sprl_init_mean), np.diag(np.square(task.sprl_init_std)))
        self.std_lb = np.array(task.sprl_std_lb)
        self.perf_reached = False
        self.info = {}

    def _kl_to_target(self, x, ref_samples, ref_logp, mu_samples, grad=False, ref_tl=None, mu_tl=None):
        """Sample estimate of KL(p || mu): half from samples of the old p (importance-weighted),
        half from samples of mu, as in the authors' code."""
        mu_tl = self.target.log_pdf(mu_samples) if mu_tl is None else mu_tl
        ref_tl = self.target.log_pdf(ref_samples) if ref_tl is None else ref_tl
        out = []
        for c, base, tl in ((ref_samples, ref_logp, ref_tl), (mu_samples, mu_tl, mu_tl)):
            lp, g = self.g.log_pdf(x, c, grad=True)
            w = np.exp(lp - base)
            out.append((np.mean(w * (lp - tl)), np.mean((w * (lp - tl + 1.0))[:, None] * g, axis=0)))
        val = 0.5 * (out[0][0] + out[1][0])
        return (val, 0.5 * (out[0][1] + out[1][1])) if grad else val

    def update(self, contexts, returns):
        x_old = self.x.copy()
        old_logp = self.g.log_pdf(x_old, contexts)

        def perf(x, grad=False):
            lp, g = self.g.log_pdf(x, contexts, grad=True)
            w = np.exp(lp - old_logp) * returns
            return (np.mean(w), np.mean(w[:, None] * g, axis=0)) if grad else float(np.mean(w))

        kl_con = NonlinearConstraint(lambda x: self.g.kl(x_old, x), -np.inf, self.cfg.kl_eps,
                                     jac=lambda x: self.g.kl(x_old, x, grad=True)[1], keep_feasible=True)
        perf_con = NonlinearConstraint(lambda x: perf(x), self.cfg.delta, np.inf,
                                       jac=lambda x: perf(x, grad=True)[1])
        ref = self.g.sample(x_old, 1000, self.rng)
        ref_logp = self.g.log_pdf(x_old, ref)
        mu = self.target.sample(1000, self.rng)
        ref_tl, mu_tl = self.target.log_pdf(ref), self.target.log_pdf(mu)   # fixed during the solve

        x0, bounds = x_old.copy(), None
        if self._kl_to_target(x_old, ref, ref_logp, mu, ref_tl=ref_tl, mu_tl=mu_tl) > self.cfg.kl_threshold:
            d = self.space.dim
            lb, ub = np.full(len(x0), -np.inf), np.full(len(x0), np.inf)
            lb[d:2 * d] = np.log(self.std_lb)                 # floor on the std (App. E.1)
            bounds = Bounds(lb, ub, keep_feasible=True)
            x0 = np.clip(x0, lb, ub)

        if self.perf_reached or perf(x0) >= self.cfg.delta:
            self.perf_reached, mode = True, "kl"

            def objective(x):
                v, g = self._kl_to_target(x, ref, ref_logp, mu, grad=True, ref_tl=ref_tl, mu_tl=mu_tl)
                return v, g
            constraints = [kl_con, perf_con]
        else:
            mode = "performance"

            def objective(x):
                v, g = perf(x, grad=True)
                return -v, -g
            constraints = [kl_con]

        accepted = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(objective, x0, method="trust-constr", jac=True, bounds=bounds,
                               constraints=constraints,
                               options=dict(gtol=1e-4, xtol=1e-6, maxiter=self.cfg.max_iter))
            x_new = res.x
            ok = np.all(np.isfinite(x_new))
            ok &= bounds is None or bool(np.all((bounds.lb <= x_new) & (x_new <= bounds.ub)))
            if ok and self.perf_reached:
                # The authors' rule: reject if both old and new are clearly below the bar.
                ok &= not (perf(x_old) < 0.95 * self.cfg.delta and perf(x_new) < 0.95 * self.cfg.delta)
            if ok and objective(x_new)[0] <= objective(x_old)[0]:
                self.x, accepted = x_new, True
        except Exception as err:                              # keep the old curriculum, never crash
            self.info = dict(mode=mode, accepted=False, error=str(err)[:80])
            return
        self.info = dict(mode=mode, accepted=accepted)

    def sample(self):
        for _ in range(100):
            c = self.g.sample(self.x, 1, self.rng)[0]
            if self.space.contains(c):
                return c
        # The Gaussian has drifted mostly outside C: fall back like the authors do.
        m, _ = self.g.unpack(self.x)
        return self.space.uniform(1, self.rng)[0] if self.space.contains(m) else self.space.clip(c)

    def stats(self):
        m, L = self.g.unpack(self.x)
        sd = np.sqrt(np.diag(L @ L.T))
        return dict(mean_pos=m[0], mean_width=m[1], std_pos=sd[0], std_width=sd[1],
                    perf_reached=self.perf_reached, **self.info)
