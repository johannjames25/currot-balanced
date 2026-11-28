"""
The outer loop of Algorithm 1. One iteration = collect 4096 steps (the teacher updates itself
every M finished episodes while this happens) + one PPO update. That is one "epoch" on the
x-axis of the figures.

Long runs survive interruptions: every 10 epochs the whole run, including every random-number
stream, is saved to checkpoint.pkl. Start the same run again and it continues from there with
exactly the same result as if it had never stopped.
"""
import os
import json
import time
import pickle
import numpy as np

from .envs import make_task, EpisodeRunner, evaluate
from .ppo import PPO
from .teachers import make_teacher


def _clean(x):
    """Make numpy values JSON-friendly (NaN becomes null)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


class TrainingRun:
    def __init__(self, method, cfg, seed, out_dir):
        self.method, self.cfg, self.seed, self.out_dir = method, cfg, seed, out_dir
        # Separate random streams, so e.g. adding an evaluation never changes the training.
        streams = np.random.SeedSequence(seed).spawn(5)
        self.rng_env, self.rng_policy, self.rng_teacher, self.rng_eval, self.rng_misc = \
            [np.random.default_rng(s) for s in streams]
        self.task = make_task(cfg.task)
        self.teacher = make_teacher(method, self.task, cfg, self.rng_teacher)
        self.agent = PPO(self.task.env_cls.obs_dim, self.task.env_cls.act_dim, cfg.ppo, self.rng_policy)
        self.episodes = []
        self.runner = EpisodeRunner(self.task, cfg.ppo.n_envs, self.teacher.sample, self._episode_end,
                                    cfg.ppo.gamma, self.rng_env)
        self.it = 0
        self.log, self.particle_hist = [], []
        self.minutes = 0.0
        # Fixed evaluation tasks: half on each target gate, the same for every evaluation.
        self.eval_contexts = self.task.target.sample_in_bounds(cfg.eval_episodes, self.rng_misc, balanced=True)
        self.eval_mode = self.task.target.nearest_mode(self.eval_contexts)

    def _episode_end(self, context, disc_return, info):
        self.teacher.episode_done(context, disc_return)
        self.episodes.append((context, disc_return, info["success"], info["passed"]))

    def iteration(self):
        t0 = time.time()
        self.episodes = []
        batch = self.agent.collect(self.runner)
        ppo_stats = self.agent.update(batch)
        self.it += 1
        rec = dict(iteration=self.it, n_episodes=len(self.episodes), teacher_updates=self.teacher.n_updates,
                   **ppo_stats)
        if self.episodes:
            ctx = np.array([e[0] for e in self.episodes])
            near = self.task.target.means[self.task.target.nearest_mode(ctx)]
            rec.update(train_return=np.mean([e[1] for e in self.episodes]),
                       train_success=np.mean([e[2] for e in self.episodes]),
                       train_passed=np.mean([e[3] for e in self.episodes]),
                       dist_pos=np.median(np.abs(ctx[:, 0] - near[:, 0])),
                       dist_width=np.median(np.abs(ctx[:, 1] - near[:, 1])))
        rec["teacher"] = self.teacher.stats()
        if self.it % self.cfg.eval_every == 0 or self.it == 1 or self.it == self.cfg.n_iters:
            res = evaluate(self.task, self.agent.act, self.eval_contexts, self.cfg.ppo.gamma, self.rng_eval)
            rec.update(eval_return=res["disc_return"].mean(), eval_success=res["success"].mean(),
                       eval_passed=res["passed"].mean(),
                       eval_success_per_mode=[res["success"][self.eval_mode == k].mean()
                                              for k in range(len(self.task.target.means))],
                       eval_passed_per_mode=[res["passed"][self.eval_mode == k].mean()
                                             for k in range(len(self.task.target.means))])
        rec["seconds"] = time.time() - t0
        self.minutes += rec["seconds"] / 60.0
        self.log.append(_clean(rec))
        self.particle_hist.append(np.asarray(self.teacher.particles(100), dtype=np.float32))
        return rec

    def checkpoint(self):
        path = os.path.join(self.out_dir, "checkpoint.pkl")
        with open(path + ".tmp", "wb") as f:
            pickle.dump(self, f)
        os.replace(path + ".tmp", path)          # atomic: a crash mid-write never corrupts the old one

    def finish(self):
        d = self.out_dir
        with open(os.path.join(d, "log.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in self.log)
        np.savez_compressed(os.path.join(d, "curriculum.npz"), particles=np.stack(self.particle_hist))
        np.savez_compressed(os.path.join(d, "policy.npz"), **self.agent.net.p)
        last = self.log[-1]
        summary = dict(method=self.method, seed=self.seed, iterations=self.it,
                       final_eval_return=last.get("eval_return"), final_eval_success=last.get("eval_success"),
                       final_eval_passed=last.get("eval_passed"), minutes=self.minutes)
        with open(os.path.join(d, "summary.json"), "w") as f:
            json.dump(_clean(summary), f, indent=2)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(_clean(self.cfg.to_dict()), f, indent=2)
        if os.path.exists(os.path.join(d, "checkpoint.pkl")):
            os.remove(os.path.join(d, "checkpoint.pkl"))
        return summary


def train(method, cfg, seed, out_dir, verbose=False, checkpoint_every=10):
    """Run (or resume) one method and seed to the end, and return its summary."""
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "checkpoint.pkl")
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            run = pickle.load(f)
        if verbose:
            print("[%s seed %d] resuming at iteration %d" % (method, seed, run.it), flush=True)
    else:
        run = TrainingRun(method, cfg, seed, out_dir)
    while run.it < cfg.n_iters:
        rec = run.iteration()
        if verbose and "eval_success" in rec:
            print("[%s seed %d] it %3d  train R %.2f  eval passed %.2f success %.2f  (%.1fs/it)" % (
                method, seed, run.it, rec.get("train_return", float("nan")), rec["eval_passed"],
                rec["eval_success"], rec["seconds"]), flush=True)
        if run.it < cfg.n_iters and run.it % checkpoint_every == 0:
            run.checkpoint()
    return run.finish()
