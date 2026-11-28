
import math
import numpy as np

from .base import ContextSpace, TargetDistribution, ContextualEnv, Task

DT = 0.01
SUBSTEPS = 10            # one env step = 10 small Euler steps
ACTION_LIMIT = 10.0
POS_LIMIT = 4.0
ACTION_GAIN = 1.5        # just the constant in the authors' code; acceleration = 1.5 * force
NOISE_STD = 0.05
START = (0.0, 0.0, 3.0, 0.0)       # x, x_dot, y, y_dot
GOAL = (0.0, -3.0)
SUCCESS_RADIUS = 0.25


class PointMassEnv(ContextualEnv):
    obs_dim = 6          # 4 state values + the 2 context values, so the policy sees the task
    act_dim = 2
    max_steps = 100

    def reset(self, context):
        self.gate_pos, self.gate_width = float(context[0]), float(context[1])
        self.ctx = np.asarray(context, dtype=np.float64)
        self.s = list(START)
        return self._obs()

    def _obs(self):
        return np.array([*self.s, self.gate_pos, self.gate_width])

    def position(self):
        return (self.s[0], self.s[2])

    def step(self, action, rng):
        ax = min(max(float(action[0]), -ACTION_LIMIT), ACTION_LIMIT)
        ay = min(max(float(action[1]), -ACTION_LIMIT), ACTION_LIMIT)
        noise = rng.normal(0.0, NOISE_STD, size=(SUBSTEPS, 2))
        x, vx, y, vy = self.s
        crashed = False
        for k in range(SUBSTEPS):
            # Euler step: position moves with the OLD velocity, exactly as in the authors' code
            nx = min(max(x + DT * vx, -POS_LIMIT), POS_LIMIT)
            ny = min(max(y + DT * vy, -POS_LIMIT), POS_LIMIT)
            nvx = vx + DT * (ACTION_GAIN * ax + noise[k, 0])
            nvy = vy + DT * (ACTION_GAIN * ay + noise[k, 1])
            # Did this little step cross the wall? If so, where along x?
            if (y >= 0.0 > ny) or (y <= 0.0 < ny):
                a = (0.0 - y) / (ny - y)
                x_cross = a * nx + (1.0 - a) * x
                if abs(x_cross - self.gate_pos) > 0.5 * self.gate_width:
                    x, vx, y, vy = x_cross, 0.0, 0.0, 0.0   # stuck on the wall
                    crashed = True
                    break
            x, vx, y, vy = nx, nvx, ny, nvy
        self.s = [x, vx, y, vy]
        dist = math.hypot(x - GOAL[0], y - GOAL[1])
        reward = math.exp(-0.6 * dist)
        return self._obs(), reward, crashed, {"success": dist < SUCCESS_RADIUS, "passed": y < 0.0}


def make_point_mass_task():
    space = ContextSpace([-4.0, 0.5], [4.0, 8.0])
    # Two narrow gates at +3 and -3, width 0.5 (App. E.2.2). Order as in the authors' code.
    target = TargetDistribution(space, means=[[3.0, 0.5], [-3.0, 0.5]],
                                covs=[1e-4 * np.eye(2), 1e-4 * np.eye(2)], density_scale=0.5)
    return Task(name="point_mass", env_cls=PointMassEnv, space=space, target=target,
                sprl_init_mean=(0.0, 4.25), sprl_init_std=(2.0, 1.875), sprl_std_lb=(0.2, 0.1875))
