"""The six curricula compared in this study, picked by name."""
from dataclasses import replace

from .base import Teacher, DefaultTeacher, RandomTeacher
from .currot import CurrOT, SuccessBuffer, SamplingSolver, AlphaSolver
from .sprl import SPRL, GaussianParams
from ..config import CurrOTConfig

# In the order the results are shown: baselines first, my extension last.
METHODS = ("default", "random", "sprl", "currot_paper", "currot", "currot_balanced")


def make_teacher(method, task, cfg, rng):
    """Build the curriculum for one method name. Everything else in the code is method-agnostic."""
    if method == "default":                    # always the target gates: no curriculum at all
        return DefaultTeacher(task, cfg.currot.ep_per_update, rng)
    if method == "random":                     # any task, uniformly
        return RandomTeacher(task, cfg.currot.ep_per_update, rng)
    if method == "sprl":                       # the authors' earlier method (paper Eq. 3)
        return SPRL(task, cfg.sprl, rng)
    if method == "currot_paper":               # CURROT as described in the paper (icml branch)
        return CurrOT(task, CurrOTConfig.paper(), rng, paper_version=True)
    if method == "currot":                     # the authors' improved CURROT (main branch)
        return CurrOT(task, cfg.currot, rng)
    if method == "currot_balanced":            # my extension: each target gate keeps its share of particles
        return CurrOT(task, replace(cfg.currot, balance_modes=True), rng)
    raise KeyError("unknown method %r, choose from %s" % (method, METHODS))
