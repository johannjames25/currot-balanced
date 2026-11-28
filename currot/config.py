"""
Every number the experiments use lives here, so nothing is hidden inside a module.

Where the numbers come from:
  * Klink et al., ICML 2022: Table 1 (delta = 4, eps = 0.5) and App. E.2.2 (PPO settings).
  * The authors' repository github.com/psclklnk/currot: branch `icml` (the paper's version)
    and branch `main` (their improved version).
  * Stable-Baselines3 1.3.0, the library version the authors used, for every PPO default.
"""
from dataclasses import dataclass, field, replace, asdict


@dataclass
class PPOConfig:
    # The paper: "PPO with 4.096 steps per policy update, a batch size of 128 and lambda = 0.99.
    # All other parameters are left to the implementation defaults" (SB3 1.3.0).
    hidden: tuple = (128, 128, 128)   # actor and critic share these three tanh layers in SB3 1.3.0
    gamma: float = 0.95               # authors' discount for the point mass
    gae_lambda: float = 0.99
    steps_per_iter: int = 4096        # one "epoch" on the x-axis of the figures
    batch_size: int = 128
    n_epochs: int = 10                # passes over each batch of data
    lr: float = 3e-4
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    n_envs: int = 1                   # SB3 1.3.0 with one environment, 4096 steps in a row


@dataclass
class CurrOTConfig:
    delta: float = 4.0                # a task counts as mastered when its return is at least this
    epsilon: float = 0.5              # how far the curriculum may move per update
    n_particles: int = 100
    ep_per_update: int = 20           # the curriculum updates every M = 20 episodes
    estimator: str = "nw"             # "nw" = Nadaraya-Watson (authors' improved), "gp" = Gaussian process (paper)
    solver: str = "sampling"          # "sampling" (authors' improved) or "alpha" (paper, App. C.2)
    wait_until_threshold: bool = True # improved version waits until the agent can do something
    alpha_grid: int = 101             # resolution of the step size in the paper's solver
    balance_modes: bool = False       # my extension: every gate of mu keeps its share of the particles

    @staticmethod
    def paper():
        """The version described in the paper (icml branch)."""
        return CurrOTConfig(n_particles=200, ep_per_update=40, estimator="gp", solver="alpha",
                            wait_until_threshold=False)


@dataclass
class SPRLConfig:
    delta: float = 4.0
    kl_eps: float = 0.25              # trust region KL(q || p) <= 0.25
    kl_threshold: float = 8000.0      # keep a floor on the std while KL(p || mu) is above this (App. E.1)
    ep_per_update: int = 20
    max_iter: int = 1000              # SciPy's default for trust-constr, as in the authors' code


@dataclass
class Config:
    task: str = "point_mass"
    n_iters: int = 200                # 200 x 4096 steps = the paper's budget
    eval_every: int = 5
    eval_episodes: int = 100          # half on each target gate
    ppo: PPOConfig = field(default_factory=PPOConfig)
    currot: CurrOTConfig = field(default_factory=CurrOTConfig)
    sprl: SPRLConfig = field(default_factory=SPRLConfig)

    def to_dict(self):
        return asdict(self)


def make_config(**overrides):
    """The paper's setting; pass e.g. n_iters=50 to change a top-level value."""
    return replace(Config(), **overrides)
