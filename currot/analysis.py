"""
Turns finished runs into one results table and three figures. Nothing here trains anything.

  summary.md / summary.csv   every method, mean +- std over seeds, plus the per-seed numbers
  learning_curves.png        how often the agent gets through the wall / reaches the goal
  gates.png                  each gate separately, authors' CURROT vs my balanced version
  curricula.png              where each curriculum puts its training tasks over time

"Passed" = the ball got through the wall; "success" = it also stopped within 0.25 of the goal.
"""
import os
import csv
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from .teachers import METHODS  # noqa: E402

NAMES = {"default": "Default", "random": "Random", "sprl": "SPRL",
         "currot_paper": "CURROT (paper)", "currot": "CURROT (authors' improved)",
         "currot_balanced": "CURROT, balanced (mine)"}
COLORS = {"default": "#e34948", "random": "#6250d6", "sprl": "#e87ba4",
          "currot_paper": "#1baf7a", "currot": "#2a78d6", "currot_balanced": "#eb6834"}
STYLES = {"default": "-.", "random": ":", "sprl": "--"}     # baselines also differ by line style
GATES = ["gate at +3", "gate at −3"]                         # order of the target's two modes

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 11, "lines.linewidth": 2.2,
                     "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- reading the runs

def load_runs(results_dir):
    """{method: [run, ...]} for every run that finished (has a summary.json)."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(results_dir, "*", "seed_*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        with open(os.path.join(d, "log.jsonl")) as f:
            log = [json.loads(line) for line in f if line.strip()]
        runs.setdefault(os.path.basename(os.path.dirname(d)), []).append(dict(
            seed=int(d.rsplit("_", 1)[1]), log=log,
            particles=np.load(os.path.join(d, "curriculum.npz"))["particles"]))
    return {m: sorted(runs[m], key=lambda r: r["seed"]) for m in METHODS if m in runs}


def evaluations(run, key):
    """Epochs and values of one evaluated quantity (every 5 epochs)."""
    rows = [r for r in run["log"] if key in r]
    return np.array([r["iteration"] for r in rows]), np.array([r[key] for r in rows], dtype=float)


def run_metrics(run):
    """The numbers the table reports for one run."""
    epochs, passed = evaluations(run, "eval_passed")
    _, success = evaluations(run, "eval_success")
    _, per_gate = evaluations(run, "eval_passed_per_mode")
    # first epoch each gate is passed in at least 90 % of its episodes
    first = [epochs[np.argmax(per_gate[:, k] >= 0.9)] if (per_gate[:, k] >= 0.9).any() else None
             for k in range(per_gate.shape[1])]
    both = None if None in first else int(max(first))
    # after first mastering, how often does it fall back to 60 % or less?
    hit = np.nonzero(passed >= 0.9)[0]
    later = passed[hit[0]:] if hit.size else np.array([])
    drops = int(np.sum((later[1:] <= 0.6) & (later[:-1] > 0.6))) if hit.size else None
    return dict(final_passed=passed[-1], avg_passed=passed.mean(), final_success=success[-1],
                avg_success=success.mean(), both_gates_epoch=both,
                gate_gap=None if None in first else int(abs(first[0] - first[1])), drops=drops)


def _mean_std(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None
    return v.mean(), (v.std(ddof=1) if v.size > 1 else 0.0)


# ---------------------------------------------------------------- the table

COLUMNS = [("final_passed", "Final passed", 2), ("avg_passed", "Avg passed", 2),
           ("final_success", "Final success", 2), ("avg_success", "Avg success", 2),
           ("both_gates_epoch", "Both gates ≥ 0.9 by epoch", 0), ("gate_gap", "Gap between gates (epochs)", 0),
           ("drops", "Drops after mastering", 1)]


def write_table(runs, out_dir):
    metrics = {m: [run_metrics(r) for r in rs] for m, rs in runs.items()}
    lines = ["# Results", "",
             "Mean ± std over seeds. Passed = got through the wall, success = also reached the goal, "
             "both measured on 100 target tasks (50 per gate). Averages are over all 41 evaluations.", "",
             "| Method | " + " | ".join(c[1] for c in COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for m, per in metrics.items():
        cells = []
        for key, _, digits in COLUMNS:
            ms = _mean_std([p[key] for p in per])
            if ms is None:                   # never reached both gates, so these numbers don't exist
                cells.append("never" if key == "both_gates_epoch" else "n/a")
            else:
                missing = sum(p[key] is None for p in per)
                cells.append("%.*f ± %.*f%s" % (digits, ms[0], digits, ms[1],
                                                " (%d/%d)" % (len(per) - missing, len(per)) if missing else ""))
        lines.append("| %s | %s |" % (NAMES[m], " | ".join(cells)))

    lines += ["", "## Per seed (final passed / avg success / both gates by epoch)", ""]
    for m, per in metrics.items():
        lines.append("* %s: %s" % (NAMES[m], " · ".join(
            "%.2f / %.2f / %s" % (p["final_passed"], p["avg_success"], p["both_gates_epoch"] or "never")
            for p in per)))

    # With 3 seeds, call a difference clear only if every seed of one beats every seed of the other.
    if "currot" in metrics:
        lines += ["", "## Against the authors' CURROT: clear = the seed ranges do not overlap", ""]
        for m in metrics:
            if m == "currot":
                continue
            notes = []
            for key, label, _ in [("avg_passed", "avg passed", 0), ("avg_success", "avg success", 0),
                                  ("both_gates_epoch", "both gates by epoch", 0)]:
                a = [p[key] for p in metrics[m]]
                b = [p[key] for p in metrics["currot"]]
                if None in a or None in b:
                    continue
                if min(a) > max(b) or max(a) < min(b):
                    better = (np.mean(a) > np.mean(b)) != (key == "both_gates_epoch")
                    notes.append("%s %s" % (label, "clearly better" if better else "clearly worse"))
                else:
                    notes.append("%s within seed noise" % label)
            lines.append("* %s: %s" % (NAMES[m], "; ".join(notes) if notes else "never learns both gates"))

    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed"] + [c[0] for c in COLUMNS])
        for m, per in metrics.items():
            for run, p in zip(runs[m], per):
                w.writerow([m, run["seed"]] + [p[c[0]] for c in COLUMNS])
    return text


# ---------------------------------------------------------------- the figures

def plot_learning_curves(runs, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, key, title in zip(axes, ["eval_passed", "eval_success"],
                              ["Got through the wall (passed)", "Reached the goal (success)"]):
        for m, rs in runs.items():
            curves = [evaluations(r, key) for r in rs]
            n = min(len(c[0]) for c in curves)
            epochs, y = curves[0][0][:n], np.stack([c[1][:n] for c in curves])
            se = y.std(0, ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0 * y[0]
            ax.plot(epochs, y.mean(0), color=COLORS[m], ls=STYLES.get(m, "-"), label=NAMES[m])
            ax.fill_between(epochs, y.mean(0) - se, y.mean(0) + se, color=COLORS[m], alpha=0.12, lw=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch (4096 steps each)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Share of 100 target episodes")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("Learning curves: mean ± standard error over %d seeds" % len(next(iter(runs.values()))),
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_curves.png"), dpi=160)
    plt.close(fig)


def plot_gates(runs, out_dir, methods=("currot", "currot_balanced")):
    """Each gate on its own line: shows when one gate is learned long after the other."""
    methods = [m for m in methods if m in runs]
    n_seeds = max(len(runs[m]) for m in methods)
    fig, axes = plt.subplots(len(methods), n_seeds, figsize=(4.4 * n_seeds, 3.1 * len(methods)),
                             sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(methods):
        for j, run in enumerate(runs[m]):
            epochs, g = evaluations(run, "eval_passed_per_mode")
            ax = axes[i, j]
            ax.plot(epochs, g[:, 0], color="#2a78d6", label=GATES[0])
            ax.plot(epochs, g[:, 1], color="#eb6834", ls="--", label=GATES[1])
            ax.set_title("%s, seed %d" % (NAMES[m], run["seed"]), loc="left", fontsize=11.5)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Passed, per gate")
    axes[0, -1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gates.png"), dpi=160)
    plt.close(fig)


def plot_curricula(runs, out_dir, seed=0, epochs=(1, 40, 80, 200),
                   methods=("sprl", "currot_paper", "currot", "currot_balanced")):
    """Where the training tasks are, at a few epochs. Circles = the two target gates."""
    methods = [m for m in methods if m in runs]
    fig, axes = plt.subplots(len(methods), len(epochs), figsize=(10, 2.35 * len(methods)),
                             sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(methods):
        particles = [r for r in runs[m] if r["seed"] == seed][0]["particles"]
        for j, e in enumerate(epochs):
            p = particles[min(e, len(particles)) - 1]
            ax = axes[i, j]
            ax.scatter(p[:, 0], p[:, 1], s=12, color=COLORS[m], alpha=0.75, lw=0)
            ax.scatter([-3, 3], [0.5, 0.5], s=140, facecolors="none", edgecolors="#111", lw=1.4)
            ax.text(0.5, 0.86, "−3 side: %d%%" % round(100 * np.mean(p[:, 0] < 0)), transform=ax.transAxes,
                    ha="center", fontsize=10.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
            ax.set_xlim(-4.3, 4.3)
            ax.set_ylim(0, 8.3)
            ax.set_xticks([-3, 0, 3])
            ax.set_yticks([1, 4, 8])
            if i == 0:
                ax.set_title("epoch %d" % e)
            if j == 0:
                ax.set_ylabel(NAMES[m].replace(" (", "\n(").replace(", ", ",\n") + "\nwidth", fontsize=10)
            if i == len(methods) - 1:
                ax.set_xlabel("gate position")
    fig.suptitle("Curriculum particles, seed %d" % seed, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curricula.png"), dpi=160)
    plt.close(fig)


def make_report(results_dir, figures_dir):
    """The whole analysis: table plus three figures. Returns the table as text."""
    os.makedirs(figures_dir, exist_ok=True)
    runs = load_runs(results_dir)
    text = write_table(runs, figures_dir)
    plot_learning_curves(runs, figures_dir)
    plot_gates(runs, figures_dir)
    plot_curricula(runs, figures_dir)
    return text
