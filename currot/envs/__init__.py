from .base import ContextSpace, TargetDistribution, Task, EpisodeRunner, evaluate
from .point_mass import make_point_mass_task

# Adding a task = writing an env + a make_* function and registering it here.
TASKS = {"point_mass": make_point_mass_task}


def make_task(name):
    if name not in TASKS:
        raise KeyError("unknown task %r, choose from %s" % (name, sorted(TASKS)))
    return TASKS[name]()
