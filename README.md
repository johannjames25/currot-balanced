# CURROT on the two-gate point mass

A NumPy re-implementation of **Klink, Yang, D'Eramo, Pajarinen, Peters, "Curriculum
Reinforcement Learning via Constrained Optimal Transport" (ICML 2022)**, the baselines the paper
compares against, and my extension, *mode-balanced CURROT*.

A ball has to pass a gate in a wall to reach a goal. A task (context) is the gate's position and
width; the tasks we care about are two narrow gates, at −3 and +3. A beginner never squeezes
through those by luck, so each method builds a curriculum of easier tasks first.

## Run it

```bash
pip install -r requirements.txt
python main.py                      # 6 methods x 3 seeds, 200 epochs x 4096 steps each
```

`main.py` trains every run (several at a time) and then writes `figures/summary.md` and the
figures. Progress goes to the screen and to `logs/run.log`. On 2 CPU cores the full study takes
about 40 minutes; `--jobs` sets how many runs train at once.

If it stops (laptop asleep, terminal closed), run the same command again: finished runs are
skipped and unfinished ones continue from their last checkpoint, with identical results.

Other options: `--methods currot currot_balanced`, `--seeds 0`, `--report-only`.

## The methods

| Name | What it is |
|---|---|
| `default` | always train on the two target gates (no curriculum) |
| `random` | any task, uniformly |
| `sprl` | self-paced RL, the authors' earlier method: one Gaussian, KL divergence (paper Eq. 3) |
| `currot_paper` | CURROT as in the paper: Gaussian-process estimate, joint step-size solver, 200 particles |
| `currot` | the authors' improved CURROT (their GitHub `main` branch): kernel estimate, per-particle sampling, 100 particles |
| `currot_balanced` | my extension: the authors' improved CURROT, but each target gate keeps half the particles, and failing particles are repaired and aimed within their own gate |

## Layout

```
main.py                    the one entry point
currot/
  config.py                every setting, in one place
  trainer.py               the training loop (Algorithm 1), checkpoints
  ppo.py                   the learner: PPO matched to Stable-Baselines3 1.3.0
  envs/                    the task: base.py (shared parts), point_mass.py
  teachers/                the curricula: base.py (Default, Random), sprl.py, currot.py (all three CURROTs)
  ot.py                    optimal transport: assignment, W2, sliced-Wasserstein step
  estimators.py            the performance estimate: Nadaraya-Watson, Gaussian process
  analysis.py              the results table and figures
results/<method>/seed_<k>/ log.jsonl, summary.json, curriculum.npz, policy.npz, config.json
figures/                   summary.md, summary.csv, learning_curves.png, gates.png, curricula.png
logs/run.log               the progress log
```

To add a task: write an environment and a `make_<task>()` in `currot/envs/` and add it to
`TASKS`. To add a method: subclass `Teacher` in `currot/teachers/` and add a line to `make_teacher`.
