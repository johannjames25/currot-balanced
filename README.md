# CURROT on the two-gate point mass, with a mode-balanced extension

This is my reproduction of **CURROT**, from *Curriculum Reinforcement Learning via Constrained Optimal
Transport* by Klink, Yang, D'Eramo, Pajarinen and Peters (ICML 2022), together with the baselines the
paper compares against and a small extension of my own. Everything is written from scratch in NumPy and
SciPy, runs on a CPU, and the whole study is reproduced by one command.

## The problem

A ball starts above a wall and has to pass through a gate to reach a goal on the other side. Each task
(context) is one gate: its position and its width. The tasks we actually care about are two narrow gates,
0.5 wide, at −3 and +3. Trained only on those, the agent essentially never finds the gap by chance, so it
never learns. A curriculum fixes this by starting with easy gates (wide, central) and moving towards the
two targets as the agent improves.

CURROT does this by keeping the curriculum as a cloud of 100 training contexts (particles). Every 20
episodes it estimates how well the agent would do on any context, repairs particles the agent is predicted
to fail, and moves each particle a small step towards the targets, using optimal transport, only to places
the agent can still solve.

## What I did

1. **Reproduced both versions of CURROT.** The paper version (Gaussian process, all particles moved
   together along straight lines, 200 particles) and the authors' improved version from their GitHub
   `main` branch (Nadaraya-Watson estimate, each particle moved separately, 100 particles).
2. **Implemented the paper's baselines:** SPRL (the authors' earlier, Gaussian-based method), training
   directly on the targets (Default), and uniform random tasks (Random).
3. **Matched the learner to the paper.** PPO with the same settings as Stable-Baselines3 1.3.0, the library
   the authors used, so the comparison tests the curriculum and not the learner.
4. **Found a weakness and fixed it** (below).

## What I found, and the extension

Looking at each target gate separately, the improved CURROT often learned one gate long before the other:
35 to 40 epochs later in two of three seeds. Its curriculum swung to one side; in seed 0, none of its
training contexts were on the −3 side at epoch 80.

The cause is the repair step. A particle the agent is predicted to fail is moved to the nearest past
success, and early in training those come mostly from the gate learned first. So the slower gate keeps
losing its practice tasks, even though the optimal-transport step points towards both gates.

**Mode-balanced CURROT** assigns every particle to one target gate (through its optimal-transport partner
in the target distribution, giving exactly half per gate) and keeps repair and the step towards the target
within that gate. Nothing else in CURROT changes; it is one flag, `balance_modes`, and about fifteen lines
in `currot/teachers/currot.py`.

## Results

6 methods × 3 seeds × 200 epochs (one epoch = 4096 steps followed by one PPO update). Scores are measured
on 100 evaluation contexts sampled from the target distribution (50 per gate), one episode each, every 5
epochs. *Passed* means the ball got through the wall; *success* means it also reached the goal.

| Method | Final passed | Final success | Avg. success | Both gates ≥ 0.9 by epoch |
|---|---|---|---|---|
| Default (targets only) | 0.00 | 0.00 | 0.00 | never |
| Random | 0.30 | 0.13 | 0.11 | never |
| SPRL | 0.49 | 0.49 | 0.42 | never (one gate only) |
| CURROT, paper version | 0.98 | 0.44 | 0.20 | 127 |
| CURROT, authors' improved version | 0.96 | 0.96 | 0.64 | 73 (90, 60, 70) |
| **CURROT, mode-balanced (mine)** | **0.98** | **0.98** | **0.72** | **53 (50, 55, 55)** |

- Without a curriculum nothing is learned, and SPRL settles on a single gate in every seed.
- The authors' improvements matter: both gates by epoch 73 instead of 127.
- With balancing, the curriculum stays at 50/50 across the two gates throughout training, the gap between
  the gates drops from 25 to 7 epochs on average, and both are learned about 20 epochs sooner. Final
  performance is the same; the gain is in speed and balance.

| Learning curves | Each gate separately |
|---|---|
| ![learning curves](figures/learning_curves.png) | ![per-gate curves](figures/gates.png) |

Where the training contexts are at epochs 1, 40, 80 and 200 (seed 0):

![curricula](figures/curricula.png)

Full table: [`figures/summary.md`](figures/summary.md). The complete run log is in `logs/run.log`
(18 runs, 37 minutes on 2 CPU cores).

## Running it

```bash
pip install -r requirements.txt
python main.py --report-only        # rebuild the table and figures from the saved runs (seconds)
python main.py                      # retrain everything: 6 methods x 3 seeds (about 40 min on 2 cores)
```

Finished runs are skipped, and an interrupted run continues from its last checkpoint with identical
results. Useful options: `--methods currot currot_balanced`, `--seeds 0`, `--jobs 4` (runs in parallel).
To retrain without touching the saved results, add `--results results_new --figures figures_new`.

## Code layout

```
main.py                    entry point: trains the unfinished runs, then writes the report
currot/
  config.py                every setting in one place, with its source
  trainer.py               the training loop (Algorithm 1), evaluation, checkpoints
  ppo.py                   PPO (actor-critic), written in NumPy to match Stable-Baselines3 1.3.0
  envs/                    base.py (context space, target, episode runner), point_mass.py (the task)
  teachers/                base.py (Default, Random), sprl.py, currot.py (all three CURROT versions)
  estimators.py            the performance estimate: Nadaraya-Watson and Gaussian process
  ot.py                    optimal transport: assignment, W2, sliced-Wasserstein step
  analysis.py              results table and figures
results/<method>/seed_<k>/ log.jsonl, summary.json, curriculum.npz, policy.npz, config.json
figures/                   summary.md, summary.csv, learning_curves.png, gates.png, curricula.png
logs/run.log               progress log of the full run
```

To add a task, write an environment and a `make_<task>()` in `currot/envs/` and register it in `TASKS`.
To add a method, subclass `Teacher` in `currot/teachers/` and add it to `make_teacher`.

## Limitations

Three seeds and one environment. The balanced version needs to know the target's modes (here, the two
gates); for targets without clear modes they would have to be found first, for example by clustering
samples of the target. Testing on targets with more modes is the natural next step.

## References

1. P. Klink, H. Yang, C. D'Eramo, J. Pajarinen, J. Peters. *Curriculum Reinforcement Learning via
   Constrained Optimal Transport.* ICML 2022. Authors' code: https://github.com/psclklnk/currot
2. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.*
   arXiv:1707.06347, 2017.
3. P. Huang, M. Xu, J. Zhu, L. Shi, F. Fang, D. Zhao. *Curriculum Reinforcement Learning using Optimal
   Transport via Gradual Domain Adaptation.* NeurIPS 2022.

This is an independent re-implementation for study purposes; all credit for CURROT goes to the original
authors.
