"""
CURROT study, start to finish.

    python main.py                                     # all 6 methods x 3 seeds, the paper's budget
    python main.py --methods currot currot_balanced    # only some methods
    python main.py --report-only                       # redo the table and figures from finished runs

What main() does:
  1. train every (method, seed) pair that has not finished yet, several at a time
  2. read all finished runs and write the results table and the figures

Interrupted? Run the same command again: finished runs are skipped and unfinished ones
continue from their last checkpoint.
"""
import os
import time
import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from currot import make_config, train, METHODS
from currot.analysis import make_report, NAMES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 1)),
                   help="how many runs train at the same time (one CPU core each)")
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--report-only", action="store_true")
    return p.parse_args()


def make_logger(path):
    """Print progress and keep a copy in logs/run.log."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log = logging.getLogger("currot")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def run_one(method, seed, results_dir):
    """One full training run, in its own process. Returns its summary."""
    out_dir = os.path.join(results_dir, method, "seed_%d" % seed)
    return train(method, make_config(), seed, out_dir)


def train_all(methods, seeds, jobs, results_dir, log):
    todo = [(m, s) for m in methods for s in seeds
            if not os.path.exists(os.path.join(results_dir, m, "seed_%d" % s, "summary.json"))]
    log.info("%d runs to train (%d already finished), %d at a time", len(todo),
             len(methods) * len(seeds) - len(todo), jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_one, m, s, results_dir): (m, s) for m, s in todo}
        for done, future in enumerate(as_completed(futures), 1):
            m, s = futures[future]
            r = future.result()
            log.info("[%2d/%d] %-26s seed %d  passed %.2f  success %.2f  (%.1f min)", done, len(todo),
                     NAMES[m], s, r["final_eval_passed"], r["final_eval_success"], r["minutes"])


def main():
    args = parse_args()
    log = make_logger(os.path.join("logs", "run.log"))
    start = time.time()
    if not args.report_only:
        log.info("Training %s on seeds %s", ", ".join(args.methods), args.seeds)
        train_all(args.methods, args.seeds, args.jobs, args.results, log)
        log.info("All runs finished in %.0f min", (time.time() - start) / 60)
    table = make_report(args.results, args.figures)
    log.info("Results table and figures written to %s/", args.figures)
    print("\n" + table)


if __name__ == "__main__":      # needed on Windows, where every worker process re-imports this file
    main()
