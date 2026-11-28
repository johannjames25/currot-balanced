"""
Optimal transport between two clouds of equally weighted points.

For N points against N points the cheapest way to move one cloud onto the other is simply a
pairing (each point goes to exactly one partner), so W2 becomes an assignment problem
(paper App. A) and SciPy's linear_sum_assignment solves it exactly. No commercial solver needed.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def sq_dists(a, b):
    """Matrix of squared Euclidean distances ||a_i - b_j||^2."""
    return np.sum((np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :]) ** 2, axis=-1)


def assignment(source, target):
    """Optimal pairing. With more sources than targets it picks the best subset of sources,
    which is exactly what the B+ sub-selection in App. C.1 needs. Returns (rows, cols)."""
    return linear_sum_assignment(sq_dists(source, target))


def wasserstein2(a, b):
    """Exact W2 between two equal-size clouds: sqrt of the mean squared distance of the best pairing."""
    rows, cols = assignment(a, b)
    return float(np.sqrt(np.mean(np.sum((a[rows] - b[cols]) ** 2, axis=-1))))


def sliced_wasserstein_step(source, target, rng, n_directions=100):
    """Port of the authors' sliced_wasserstein.py (the direction their improved solver aims in).

    Look at both clouds along a random direction: in 1-D the optimal pairing is just
    "sort both and match in order". Do that for 100 directions and average the moves.
    Returns, for every source point, a displacement towards the target cloud.
    Note: in 2-D this moves a point only about HALF of the way, because a shift is seen
    at cos^2 strength along a random direction and that averages to 1/2. It is an aim, not a jump.
    """
    n = source.shape[0]
    dirs = rng.standard_normal((n_directions, source.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    sp, tp = dirs @ source.T, dirs @ target.T                    # (directions, points)
    rank = np.argsort(np.argsort(sp, axis=-1), axis=-1)          # where each source point sits in the order
    t_sorted = np.sort(tp, axis=-1)
    diffs = np.take_along_axis(t_sorted, rank, axis=-1) - sp     # 1-D move of each source point
    return diffs.T @ dirs / n_directions
