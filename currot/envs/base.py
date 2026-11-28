"""
The pieces every task shares: the context space, the target distribution mu(c), and the
two loops that play episodes (one for training, one for evaluation).

A new task only has to provide a ContextualEnv subclass and a make_<task>() function that
fills in a Task. Nothing else in the package knows about the point mass.
"""
from dataclasses import dataclass
import numpy as np


class ContextSpace:
    """A box of allowed contexts, lb <= c <= ub."""

    def __init__(self, lb, ub):
        self.lb = np.asarray(lb, dtype=np.float64)
        self.ub = np.asarray(ub, dtype=np.float64)
        self.dim = self.lb.size

    def contains(self, c):
        c = np.asarray(c)
        return np.all((c >= self.lb) & (c <= self.ub), axis=-1)

    def clip(self, c):
        return np.clip(c, self.lb, self.ub)

    def uniform(self, n, rng):
        return rng.uniform(self.lb, self.ub, size=(n, self.dim))


class TargetDistribution:
    """mu(c): a mixture of Gaussians, the tasks we actually want solved."""

    def __init__(self, space, means, covs, weights=None, density_scale=1.0):
        self.space = space
        self.means = np.asarray(means, dtype=np.float64)
        self.covs = np.asarray(covs, dtype=np.float64)
        k = len(self.means)
        self.weights = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, dtype=np.float64)
        # The authors multiply the density by 0.5 because half of each narrow gate's Gaussian
        # lies below the minimum width and is cut off. Only SPRL uses the density.
        self.density_scale = float(density_scale)
        self._chol = np.linalg.cholesky(self.covs)

    def _counts(self, n, rng, balanced):
        if balanced:
            # Same split as the authors' sampler: equal shares, the leftover goes to the last mode.
            counts = np.full(len(self.means), n // len(self.means))
            counts[-1] += n - counts.sum()
            return counts
        return rng.multinomial(n, self.weights)

    def sample(self, n, rng, balanced=True):
        parts = []
        for k, m in enumerate(self._counts(n, rng, balanced)):
            parts.append(self.means[k] + rng.standard_normal((m, len(self.means[k]))) @ self._chol[k].T)
        return np.concatenate(parts, axis=0)

    def sample_in_bounds(self, n, rng, balanced=True):
        """Rejection sampling inside the context space, mode by mode, so the mode counts survive."""
        parts = []
        for k, m in enumerate(self._counts(n, rng, balanced)):
            got = np.zeros((0, self.space.dim))
            while got.shape[0] < m:
                s = self.means[k] + rng.standard_normal((2 * m + 2, self.space.dim)) @ self._chol[k].T
                got = np.concatenate([got, s[self.space.contains(s)]], axis=0)
            parts.append(got[:m])
        out = np.concatenate(parts, axis=0)
        return out if balanced else out[rng.permutation(n)]

    def log_pdf(self, c):
        c = np.atleast_2d(c)
        logs = []
        for m, L, w in zip(self.means, self._chol, self.weights):
            z = np.linalg.solve(L, (c - m).T).T
            logs.append(np.log(w) - 0.5 * np.sum(z * z, axis=-1) - np.sum(np.log(np.diag(L)))
                        - 0.5 * len(m) * np.log(2 * np.pi))
        logs = np.stack(logs, axis=0)
        top = logs.max(axis=0)
        return np.log(self.density_scale) + top + np.log(np.exp(logs - top).sum(axis=0))

    def nearest_mode(self, c):
        d = np.linalg.norm(np.atleast_2d(c)[:, None, :] - self.means[None], axis=-1)
        return np.argmin(d, axis=-1)


class ContextualEnv:
    """One environment whose task is set by a context. Subclasses implement reset/step."""
    obs_dim = None
    act_dim = None
    max_steps = None

    def reset(self, context):
        raise NotImplementedError

    def step(self, action, rng):
        """Returns (obs, reward, terminated, info). Time limits are handled by the runner."""
        raise NotImplementedError


@dataclass
class Task:
    name: str
    env_cls: type
    space: ContextSpace
    target: TargetDistribution
    sprl_init_mean: tuple
    sprl_init_std: tuple
    sprl_std_lb: tuple


class EpisodeRunner:
    """Plays episodes back to back in `n` environments and hands out one step at a time.

    When an episode ends, `on_episode_end(context, discounted_return, info)` runs BEFORE the
    environment is reset. That way the teacher can update first and the very next context
    already comes from the new curriculum, the same order as the authors' SelfPacedWrapper.
    """

    def __init__(self, task, n, sample_context, on_episode_end, gamma, rng):
        self.task, self.n, self.gamma, self.rng = task, n, gamma, rng
        self.sample_context = sample_context
        self.on_episode_end = on_episode_end
        self.envs = [task.env_cls() for _ in range(n)]
        self.obs = np.stack([self._reset(i) for i in range(n)])

    def _reset(self, i):
        env = self.envs[i]
        env.context = np.asarray(self.sample_context(), dtype=np.float64)
        env.t, env.disc_return = 0, 0.0
        env.success = env.passed = False
        return env.reset(env.context)

    def step(self, actions):
        next_obs = np.empty_like(self.obs)
        rewards = np.zeros(self.n)
        dones = np.zeros(self.n, dtype=bool)
        timeouts = np.zeros(self.n, dtype=bool)
        final_obs = self.obs.copy()
        for i, env in enumerate(self.envs):
            obs, r, terminated, info = env.step(actions[i], self.rng)
            env.disc_return += self.gamma ** env.t * r
            env.t += 1
            env.success |= info["success"]
            env.passed |= info["passed"]
            rewards[i] = r
            timeouts[i] = env.t >= env.max_steps and not terminated
            dones[i] = terminated or timeouts[i]
            final_obs[i] = obs
            if dones[i]:
                self.on_episode_end(env.context.copy(), env.disc_return,
                                    dict(success=env.success, passed=env.passed, length=env.t))
                obs = self._reset(i)
            next_obs[i] = obs
        self.obs = next_obs
        return next_obs, rewards, dones, timeouts, final_obs


def evaluate(task, policy_fn, contexts, gamma, rng, record=False):
    """One episode per given context with the stochastic policy (as the authors evaluate).
    Returns arrays: discounted return, success (reached the goal), passed (got through the wall)."""
    n = len(contexts)
    envs = [task.env_cls() for _ in range(n)]
    obs = np.stack([e.reset(c) for e, c in zip(envs, contexts)])
    alive = np.ones(n, dtype=bool)
    ret, success, passed = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    paths = [[e.position()] for e in envs] if record else None
    for t in range(envs[0].max_steps):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        act = policy_fn(obs[idx])
        for j, i in enumerate(idx):
            obs[i], r, terminated, info = envs[i].step(act[j], rng)
            ret[i] += gamma ** t * r
            success[i] |= info["success"]
            passed[i] |= info["passed"]
            if record:
                paths[i].append(envs[i].position())
            if terminated:
                alive[i] = False
    out = dict(disc_return=ret, success=success, passed=passed)
    if record:
        out["paths"] = [np.array(p) for p in paths]
    return out
