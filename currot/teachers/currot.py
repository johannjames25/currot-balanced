"""
CURROT (Klink et al., ICML 2022), Algorithm 1: both of the authors' versions and my balanced one.

The curriculum is N particles. Every M episodes:
  1. file the episodes into B+ (good enough) and B- (not yet),        SuccessBuffer
  2. fit an estimate J_hat(c) of the agent's return on B+ and B-,     estimators.py
  3. move the particles towards mu, keeping J_hat >= delta where they land
     and moving only a little,                                         SamplingSolver / AlphaSolver
which approximately solves paper Eq. 7:
     min_p W2(p, mu)   s.t.  p(c) > 0 => J(pi, c) >= delta,   W2(p, q) <= eps
"""
import numpy as np

from .base import Teacher
from ..ot import sq_dists, assignment, wasserstein2, sliced_wasserstein_step
from ..estimators import NadarayaWatson, GaussianProcess


class SuccessBuffer:
    """B+ : at most N episodes (context, return).

    Phase 1 (App. C.3), before half of B+ clears delta: B+ is a "best so far" list. New episodes
    that beat the buffer median come in, the worst go out. Proposals for new tasks are noisy
    copies of these, so the search climbs towards tasks the agent can do.
    Phase 2 (App. C.1): only real successes (return >= delta) come in. When B+ is full and clean,
    we keep the N successes that sit closest to mu, picked by an assignment against N samples of mu.
    """

    def __init__(self, space, delta, n, epsilon, rng):
        self.space, self.delta, self.n, self.rng = space, float(delta), int(n), rng
        self.delta_stds = (space.ub - space.lb) / 4.0
        self.min_stds = 0.005 * epsilon * np.ones(space.dim)
        self.contexts = np.zeros((1, space.dim))
        self.returns = np.array([-np.inf])
        self.delta_reached = False
        self.min_ret = None

    def update(self, contexts, returns, mu_samples):
        """Store what deserves it; return the episodes that were NOT stored (they go to B-)."""
        if len(contexts) >= self.n:
            raise ValueError("episodes per update must be smaller than the buffer size")
        if self.min_ret is None:
            self.min_ret = float(np.min(returns))
        if not self.delta_reached:
            keep_out = self._phase1(contexts, returns)
        else:
            keep_out = self._phase2(contexts, returns, mu_samples)
        return contexts[keep_out], returns[keep_out]

    def _phase1(self, contexts, returns):
        med = len(self.returns) // 2
        # Switch on the buffer as it was BEFORE this update, exactly like the authors' code.
        reached = bool(self.returns[med] > self.delta)
        good = returns >= self.returns[med]             # ">=" so that 0/1 rewards still work
        n_good = int(good.sum())
        drop = min(med + 1, n_good)                     # never shrink the buffer
        ret = np.concatenate([returns[good], self.returns[drop:]])
        ctx = np.concatenate([contexts[good], self.contexts[drop:]])
        order = np.argsort(ret, kind="stable")
        left_out = ~good
        if len(ret) > self.n:
            order = order[-self.n:]
            kept = set(order.tolist())
            left_out[good] = [i not in kept for i in range(n_good)]
        self.contexts, self.returns = ctx[order], ret[order]
        self.delta_reached = reached
        return left_out

    def _phase2(self, contexts, returns, mu_samples):
        good = returns >= self.delta
        n_good = int(good.sum())
        if n_good == 0:
            return ~good
        weak = self.returns < self.delta
        if not weak.any() and len(self.returns) >= self.n:
            # App. C.1: among old + new successes keep the N that are matched to the N mu samples.
            ctx = np.concatenate([self.contexts, contexts[good]])
            ret = np.concatenate([self.returns, returns[good]])
            rows, _ = assignment(ctx, mu_samples)
            kept_new = set((rows - len(self.contexts)).tolist())
            good[good] = [i in kept_new for i in range(n_good)]
            self.contexts, self.returns = ctx[rows], ret[rows]
        else:
            # B+ still holds some non-successes: new successes push out the worst of them.
            if n_good < weak.sum():
                worst = np.argpartition(self.returns, n_good)[:n_good]
                weak = np.zeros(len(self.returns), dtype=bool)
                weak[worst] = True
            self.returns = np.concatenate([returns[good], self.returns[~weak]])[:self.n]
            self.contexts = np.concatenate([contexts[good], self.contexts[~weak]])[:self.n]
        return ~good

    def success_samples(self):
        """N candidate tasks around the B+ entries (App. C.3). The worse an entry's return,
        the wider the noise around it:  sigma_i = sigma_min + (delta - R_i)/(delta - R_min) * (ub - lb)/4."""
        denom = max(self.delta - self.min_ret, 1e-8)
        scale = np.clip(self.delta - self.returns, 0.0, np.inf) / denom
        scale = np.where(np.isfinite(scale), scale, 1.0)
        stds = self.min_stds + scale[:, None] * self.delta_stds
        if not self.delta_reached:
            # Upper half only, picked in proportion to how much an entry beats the median.
            half = len(self.returns) // 2
            w = self.returns[half:] - self.returns[half - 1] if half > 0 else np.zeros(len(self.returns) - half)
            w = np.where(np.isfinite(w), np.maximum(w, 0.0), 0.0)
            w = np.full(len(w), 1.0 / len(w)) if w.sum() <= 0 else w / w.sum()
            idx = half + self.rng.choice(len(w), self.n, p=w)
        else:
            extra = self.rng.choice(len(self.returns), max(self.n - len(self.returns), 0))
            idx = np.concatenate([np.arange(len(self.returns)), extra])
        centre, std = self.contexts[idx], stds[idx]
        out = centre + self.rng.normal(0.0, 1.0, centre.shape) * std
        bad = ~self.space.contains(out)
        for _ in range(10):                             # truncated Gaussian by redrawing
            if not bad.any():
                break
            out[bad] = centre[bad] + self.rng.normal(0.0, 1.0, (bad.sum(), self.space.dim)) * std[bad]
            bad = ~self.space.contains(out)
        return self.space.clip(out)


class SamplingSolver:
    """The authors' improved particle update (main branch).

    1. Repair: particles predicted below delta jump to the nearest success sample (assignment).
    2. Aim: each particle gets a target via the sliced-Wasserstein step towards mu.
    3. Try 100 points in a ball of radius sqrt(eps) around the particle (only the half facing
       the aim if the particle is already fine), keep the one closest to the aim with J_hat > delta,
       or the best-performing one if none qualifies.

    My extension (mode_of given, method `currot_balanced`): every particle belongs to one mode of
    mu (here: one gate), decided by pairing the particles with balanced mu samples, so each gate
    keeps its share of the particles. Steps 1 and 2 then happen inside each gate's group: a
    failing particle only jumps to success samples on its own gate's side, and aims only at its
    own gate. Why: in the plain version failing particles jump to wherever B+ already has
    successes, i.e. the gate learned first, and the other gate waited 35-40 epochs in 2 of 3 seeds.
    """

    def __init__(self, space, delta, epsilon, rng, n_candidates=100, mode_of=None):
        self.space, self.delta, self.rng = space, float(delta), rng
        self.radius, self.n_cand = float(np.sqrt(epsilon)), n_candidates
        self.mode_of = mode_of            # None = plain CURROT; else maps contexts to a mode of mu

    @staticmethod
    def _jump(particles, ok, low, success, valid):
        """Send the particles marked `low` to success samples by an optimal pairing (in place)."""
        if valid.sum() >= low.sum():                    # prefer success samples that are themselves fine
            success, valid = success[valid], valid[valid]
        rows, cols = assignment(particles[low], success)
        idx = np.nonzero(low)[0][rows]
        particles[idx] = success[cols]
        ok[idx] = valid[cols]

    def repair(self, model, particles, success, groups=None):
        particles = particles.copy()
        ok = model.predict(particles) >= self.delta
        if (~ok).any():
            valid = model.predict(success) >= self.delta
            if groups is None:
                self._jump(particles, ok, ~ok, success, valid)
            else:
                success_groups = self.mode_of(success)
                for k in np.unique(groups):
                    low = ~ok & (groups == k)
                    own = success_groups == k
                    if not low.any():
                        continue
                    if own.any():                       # stay on this gate's side, reusing its few
                        reps = -(-low.sum() // own.sum())    # successes if there are fewer than needed
                        self._jump(particles, ok, low, np.tile(success[own], (reps, 1)), np.tile(valid[own], reps))
                    else:                               # this gate has no successes yet: plain CURROT
                        self._jump(particles, ok, low, success, valid)
        return particles, ok

    def __call__(self, model, particles, success, mu_samples):
        groups = None
        if self.mode_of is not None:
            _, cols = assignment(particles, mu_samples)  # each particle's mu partner decides its gate
            groups = self.mode_of(mu_samples[cols])
        start, ok = self.repair(model, particles, success, groups)
        if groups is None:
            aims = start + sliced_wasserstein_step(start, mu_samples, self.rng)
        else:
            aims = start.copy()
            mu_groups = self.mode_of(mu_samples)
            for k in np.unique(groups):                 # each group aims only at its own gate
                g = groups == k
                aims[g] = start[g] + sliced_wasserstein_step(start[g], mu_samples[mu_groups == k], self.rng)
        d = self.rng.standard_normal((self.n_cand, self.space.dim))
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        ball = d * self.rng.random((self.n_cand, 1)) ** (1.0 / self.space.dim)   # uniform in the unit ball
        to_aim = aims - start
        dist2 = np.sum(to_aim ** 2, axis=-1)
        unit = to_aim / np.maximum(dist2, 1e-12)[:, None]                      # guard: particle on its aim
        proj = unit @ ball.T                                                   # (particles, candidates)
        flipped = np.where(proj[..., None] > 0, ball[None], ball[None] - 2 * proj[..., None] * to_aim[:, None])
        flipped[~ok] = ball                                                    # struggling particles use the full ball
        radius = np.minimum(self.radius, np.sqrt(dist2))[:, None, None]
        cand = self.space.clip(start[:, None] + radius * flipped)
        perf = model.predict(cand)
        allowed = perf > self.delta
        gap = np.where(allowed, np.linalg.norm(cand - aims[:, None], axis=-1), np.inf)
        pick = np.where(allowed.any(axis=-1), gap.argmin(axis=-1), perf.argmax(axis=-1))
        return cand[np.arange(len(start)), pick], dict(moved=int(allowed.any(axis=-1).sum()))


class AlphaSolver:
    """The paper's update (App. C.2, icml branch). Pair every particle with a mu sample
    (Monge problem) and move it along the straight line by a step alpha_i in [0, 1]:
        min_alpha  mean_i (1 - alpha_i)^2 |d_i|^2
        s.t. J_hat(c_i + alpha_i d_i) >= delta  for every i,   0.5 * mean_i alpha_i^2 |d_i|^2 <= eps
    The authors solve this with IPOPT. Here it is solved exactly: with a price lambda on the
    trust region every particle wants alpha = 1/(1 + lambda) and takes the nearest allowed grid
    value; lambda is then found by bisection. Staying put (alpha = 0) is always allowed.
    """

    def __init__(self, space, delta, epsilon, grid=101):
        self.space, self.delta, self.eps = space, float(delta), float(epsilon)
        self.alphas = np.linspace(0.0, 1.0, grid)

    def repair(self, model, particles, success):
        # icml rule: the transport plan goes from ALL particles to the success samples, and only
        # the particles below delta are replaced by their partner.
        particles = particles.copy()
        low = model.predict(particles) < self.delta
        if low.any():
            _, cols = assignment(particles, success)
            particles[low] = success[cols[low]]
        return particles

    def __call__(self, model, particles, success, mu_samples):
        start = self.repair(model, particles, success)
        _, cols = assignment(start, mu_samples)
        d = mu_samples[cols] - start
        movable = model.predict(start) > self.delta
        if not movable.any():
            return start, dict(moved=0)
        cand = self.space.clip(start[:, None] + self.alphas[None, :, None] * d[:, None])
        allowed = model.predict(cand) >= self.delta
        allowed[:, 0] = True
        allowed[~movable, 1:] = False
        norm2 = np.sum(d ** 2, axis=-1)

        def choose(lam):
            want = 1.0 / (1.0 + lam)
            return self.alphas[np.where(allowed, np.abs(self.alphas - want), np.inf).argmin(axis=-1)]

        def spent(a):
            return 0.5 * np.mean(a ** 2 * norm2)

        alpha = choose(0.0)
        if spent(alpha) > self.eps:
            lo, hi = 0.0, 1.0
            while spent(choose(hi)) > self.eps and hi < 1e12:
                hi *= 4.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if spent(choose(mid)) > self.eps else (lo, mid)
            alpha = choose(hi)
        return self.space.clip(start + alpha[:, None] * d), dict(moved=int((alpha > 0).sum()))


class CurrOT(Teacher):
    def __init__(self, task, cfg, rng, paper_version=False):
        super().__init__(task, cfg.ep_per_update, rng)
        self.cfg, self.paper_version = cfg, paper_version
        self.current = self.space.uniform(cfg.n_particles, rng)        # start uniform over C
        self.buffer = SuccessBuffer(self.space, cfg.delta, cfg.n_particles, cfg.epsilon, rng)
        self.fail_ctx = np.zeros((0, self.space.dim))                  # B-: the last N failures
        self.fail_ret = np.zeros(0)
        # The icml code sets threshold_reached = True from the start; main waits for competence.
        self.started = not cfg.wait_until_threshold
        self.jitter = 1e-3 * (self.space.ub - self.space.lb)
        if cfg.estimator == "nw":
            self.model = NadarayaWatson(0.3 * np.sqrt(cfg.epsilon), rng)  # authors: h = 0.3 sqrt(eps)
        else:
            self.model = GaussianProcess()                             # kept between fits = warm start
        if cfg.solver == "sampling":
            self.solver = SamplingSolver(self.space, cfg.delta, cfg.epsilon, rng,
                                         mode_of=self.target.nearest_mode if cfg.balance_modes else None)
        else:
            self.solver = AlphaSolver(self.space, cfg.delta, cfg.epsilon, cfg.alpha_grid)
        self.info = {}

    def sample(self):
        c = self.current[self.rng.integers(len(self.current))]
        return self.space.clip(c + self.rng.uniform(-self.jitter, self.jitter))

    def particles(self, n=None):
        return self.current.copy()

    def _target_samples(self):
        # icml branch: each mu sample picks its gate at random; main branch: exactly half per gate.
        return self.target.sample(self.cfg.n_particles, self.rng, balanced=not self.paper_version)

    def _fit(self):
        ctx, ret = self.buffer.contexts, self.buffer.returns
        x = np.concatenate([self.fail_ctx, ctx])
        y = np.concatenate([self.fail_ret, ret])
        return self.model.fit(x, y)

    def update(self, contexts, returns):
        n = self.cfg.n_particles
        fail_c, fail_r = self.buffer.update(contexts, returns, self._target_samples())
        if self.started:
            self.fail_ctx = np.concatenate([self.fail_ctx, fail_c])[-n:]
            self.fail_ret = np.concatenate([self.fail_ret, fail_r])[-n:]
        model = self._fit()
        avg_perf = float(np.mean(model.predict(self.current)))
        if not self.started and avg_perf >= self.cfg.delta:
            self.started = True
        if self.started:
            self.current, info = self.solver(model, self.current, self.buffer.success_samples(),
                                             self._target_samples())
            self.info = dict(info, avg_perf=avg_perf)
        else:
            self.info = dict(avg_perf=avg_perf)

    def stats(self):
        return dict(started=self.started, w2_to_target=wasserstein2(self.current, self._target_samples()),
                    bplus=len(self.buffer.returns), **self.info)
