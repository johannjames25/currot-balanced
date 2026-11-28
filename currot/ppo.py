"""
The learner: PPO exactly as Stable-Baselines3 1.3.0 runs it (the library the authors used),
written in plain NumPy so the whole project needs nothing beyond NumPy and SciPy.

Three details matter and are easy to get wrong (my first version had all three wrong, and
that is what made CURROT forget a gate late in training):
  * actor and critic SHARE the three hidden tanh layers (net_arch=[128, 128, 128] in SB3 1.3.0)
  * an episode cut at 100 steps counts as a real ending, nothing is added for "what comes next"
  * one environment collects the 4096 steps in a row
Everything else is the library default: orthogonal initial weights (gains sqrt 2 / 0.01 / 1),
log-std starting at 0, Adam (lr 3e-4, eps 1e-5), 10 passes over the data in minibatches of 128,
advantages normalised per minibatch, clip 0.2, value-loss weight 0.5, gradient norm clipped at 0.5.
"""
import numpy as np


def orthogonal(shape_in, shape_out, gain, rng):
    """torch.nn.init.orthogonal_ for a weight stored as (in, out)."""
    rows, cols = shape_out, shape_in
    a = rng.standard_normal((rows, cols))
    if rows < cols:
        a = a.T
    q, r = np.linalg.qr(a)
    q *= np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return (gain * q).T.copy()


class ActorCritic:
    """Gaussian policy pi(a | s) = N(mean(s), exp(log_std)^2) and value function V(s).
    Both read the same three hidden layers (the "trunk"); only the last layer differs."""

    def __init__(self, obs_dim, act_dim, hidden, rng):
        self.p = {}
        d = obs_dim
        for k, h in enumerate(hidden):
            self.p["pi_W%d" % k] = orthogonal(d, h, np.sqrt(2), rng)
            self.p["pi_b%d" % k] = np.zeros(h)
            d = h
        self.n_layers = len(hidden)
        self.p["Wmu"] = orthogonal(d, act_dim, 0.01, rng)     # tiny gain: the policy starts close to 0
        self.p["bmu"] = np.zeros(act_dim)
        self.p["Wv"] = orthogonal(d, 1, 1.0, rng)
        self.p["bv"] = np.zeros(1)
        self.p["log_std"] = np.zeros(act_dim)

    def _trunk(self, prefix, x):
        acts = [x]
        for k in range(self.n_layers):
            x = np.tanh(x @ self.p["%sW%d" % (prefix, k)] + self.p["%sb%d" % (prefix, k)])
            acts.append(x)
        return acts

    def forward(self, obs):
        acts = self._trunk("pi_", obs)
        mean = acts[-1] @ self.p["Wmu"] + self.p["bmu"]
        value = (acts[-1] @ self.p["Wv"] + self.p["bv"])[:, 0]
        return mean, value, acts

    def log_prob(self, mean, actions):
        std = np.exp(self.p["log_std"])
        z = (actions - mean) / std
        return np.sum(-0.5 * z * z - self.p["log_std"] - 0.5 * np.log(2 * np.pi), axis=-1)

    def backward(self, cache, d_mean, d_value):
        """Gradients of the loss given dLoss/dmean (B, act) and dLoss/dvalue (B,)."""
        acts = cache
        g = {}
        g["Wmu"] = acts[-1].T @ d_mean
        g["bmu"] = d_mean.sum(0)
        dv = d_value[:, None]
        g["Wv"] = acts[-1].T @ dv
        g["bv"] = dv.sum(0)
        # the shared trunk receives the actor's and the critic's gradient added together
        self._trunk_back("pi_", acts, d_mean @ self.p["Wmu"].T + dv @ self.p["Wv"].T, g)
        return g

    def _trunk_back(self, prefix, acts, d_out, g):
        for k in reversed(range(self.n_layers)):
            dz = d_out * (1.0 - acts[k + 1] ** 2)            # tanh'
            g["%sW%d" % (prefix, k)] = acts[k].T @ dz
            g["%sb%d" % (prefix, k)] = dz.sum(0)
            d_out = dz @ self.p["%sW%d" % (prefix, k)].T


class Adam:
    """torch.optim.Adam, step for step."""

    def __init__(self, params, lr, eps):
        self.lr, self.eps, self.t = lr, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for k, gk in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk
            self.v[k] = 0.999 * self.v[k] + 0.001 * gk * gk
            params[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


class PPO:
    def __init__(self, obs_dim, act_dim, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.net = ActorCritic(obs_dim, act_dim, cfg.hidden, rng)
        self.opt = Adam(self.net.p, cfg.lr, cfg.adam_eps)

    def act(self, obs, deterministic=False):
        mean, _, _ = self.net.forward(np.atleast_2d(obs))
        if deterministic:
            return mean
        return mean + np.exp(self.net.p["log_std"]) * self.rng.standard_normal(mean.shape)

    def collect(self, runner):
        """Gather steps_per_iter transitions, then work out advantages with GAE(lambda)."""
        cfg, n = self.cfg, runner.n
        T = cfg.steps_per_iter // n
        obs_b = np.zeros((T, n, runner.obs.shape[1]))
        act_b = np.zeros((T, n, self.net.p["bmu"].size))
        logp_b, val_b, rew_b, done_b = (np.zeros((T, n)) for _ in range(4))
        obs = runner.obs
        for t in range(T):
            mean, value, _ = self.net.forward(obs)
            action = mean + np.exp(self.net.p["log_std"]) * self.rng.standard_normal(mean.shape)
            obs_b[t], act_b[t], val_b[t] = obs, action, value
            logp_b[t] = self.net.log_prob(mean, action)
            obs, reward, done, _, _ = runner.step(action)
            rew_b[t], done_b[t] = reward, done
        last_value = self.net.forward(obs)[1]
        adv = np.zeros((T, n))
        running = np.zeros(n)
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else val_b[t + 1]
            alive = 1.0 - done_b[t]
            delta = rew_b[t] + cfg.gamma * next_v * alive - val_b[t]
            running = delta + cfg.gamma * cfg.gae_lambda * alive * running
            adv[t] = running
        flat = lambda a: a.reshape(T * n, *a.shape[2:])       # noqa: E731
        return dict(obs=flat(obs_b), act=flat(act_b), logp=flat(logp_b), adv=flat(adv),
                    ret=flat(adv + val_b))

    def loss_and_grads(self, mb):
        """Clipped PPO loss on one minibatch and its gradient for every parameter."""
        cfg, B = self.cfg, len(mb["obs"])
        mean, value, cache = self.net.forward(mb["obs"])
        std = np.exp(self.net.p["log_std"])
        logp = self.net.log_prob(mean, mb["act"])
        adv = mb["adv"]
        adv = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)  # torch .std() is the sample std
        ratio = np.exp(logp - mb["logp"])
        clipped = np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip)
        pg_loss = -np.mean(np.minimum(ratio * adv, clipped * adv))
        v_loss = np.mean((mb["ret"] - value) ** 2)
        entropy = np.sum(0.5 + 0.5 * np.log(2 * np.pi) + self.net.p["log_std"])
        loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
        # The gradient flows through the unclipped term unless clipping is active on the side that matters.
        active = ~(((adv > 0) & (ratio > 1 + cfg.clip)) | ((adv < 0) & (ratio < 1 - cfg.clip)))
        d_logp = -(adv * ratio * active) / B
        z = (mb["act"] - mean) / std
        d_mean = d_logp[:, None] * z / std
        d_value = cfg.vf_coef * 2.0 * (value - mb["ret"]) / B
        g = self.net.backward(cache, d_mean, d_value)
        g["log_std"] = np.sum(d_logp[:, None] * (z * z - 1.0), axis=0) - cfg.ent_coef
        return loss, g, dict(pg_loss=pg_loss, v_loss=v_loss,
                             clip_frac=float(np.mean(np.abs(ratio - 1) > cfg.clip)))

    def update(self, batch):
        cfg, n = self.cfg, len(batch["obs"])
        logs = []
        for _ in range(cfg.n_epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, cfg.batch_size):
                idx = perm[s:s + cfg.batch_size]
                _, g, info = self.loss_and_grads({k: v[idx] for k, v in batch.items()})
                norm = np.sqrt(sum(np.sum(v * v) for v in g.values()))
                if norm > cfg.max_grad_norm:                   # clip_grad_norm_, same formula as torch
                    scale = cfg.max_grad_norm / (norm + 1e-6)
                    g = {k: v * scale for k, v in g.items()}
                self.opt.step(self.net.p, g)
                logs.append(info)
        return {k: float(np.mean([d[k] for d in logs])) for k in logs[0]}
