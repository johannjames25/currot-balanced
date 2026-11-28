"""
A teacher owns the curriculum. The trainer only ever asks it two things:
    sample()                    give me one context for the next episode
    episode_done(context, R)    this episode just finished with discounted return R
Every `ep_per_update` episodes the base class calls update(contexts, returns). That is the
"context distribution update" block of Algorithm 1 (the authors batch episodes the same way).
"""
import numpy as np


class Teacher:
    def __init__(self, task, ep_per_update, rng):
        self.task, self.space, self.target = task, task.space, task.target
        self.ep_per_update = int(ep_per_update)
        self.rng = rng
        self._ctx, self._ret = [], []
        self.n_updates = 0

    def sample(self):
        raise NotImplementedError

    def update(self, contexts, returns):
        pass

    def particles(self, n=100):
        """Points that show what the curriculum currently looks like (for plots only)."""
        return np.stack([self.sample() for _ in range(n)])

    def stats(self):
        return {}

    def episode_done(self, context, disc_return):
        self._ctx.append(np.asarray(context, dtype=np.float64))
        self._ret.append(float(disc_return))
        if len(self._ctx) >= self.ep_per_update:
            contexts, returns = np.stack(self._ctx), np.asarray(self._ret)
            self._ctx, self._ret = [], []
            self.update(contexts, returns)
            self.n_updates += 1


class DefaultTeacher(Teacher):
    """Baseline: always train on the target tasks. Each episode picks a gate at random, so
    both gates get trained (the authors' main branch accidentally always picks the same one)."""

    def sample(self):
        return self.target.sample_in_bounds(1, self.rng, balanced=False)[0]


class RandomTeacher(Teacher):
    """Baseline: any task in the context space, uniformly."""

    def sample(self):
        return self.space.uniform(1, self.rng)[0]
