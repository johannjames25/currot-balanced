"""CURROT (Klink et al., ICML 2022) and its baselines, re-implemented in NumPy."""
from .config import Config, make_config
from .trainer import train, TrainingRun
from .teachers import METHODS, make_teacher
from .envs import TASKS, make_task
