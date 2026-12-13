"""Spin test for comparing two brain maps.

Neighbouring regions have similar values, so a normal permutation test is too
lenient: shuffling breaks that spatial structure and the null becomes too narrow.
The spin test keeps it. I rotate the region centroids on the sphere at random,
give every region the value of the region that lands closest to it, and recompute
the correlation (Alexander-Bloch et al. 2018). The right hemisphere gets the
mirrored rotation of the left. Each rotated region is matched to exactly one
original region with the Hungarian algorithm (Vasa et al. 2018), so no region is
used twice.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr


def spin_permutations(lh, rh, n_rot=1000, seed=0):
    """Return an (n_rot, n_lh + n_rh) array of region indices after each rotation."""
    rng = np.random.default_rng(seed)
    reflect = np.diag([-1, 1, 1])
    n_l = len(lh)
    perms = np.empty((n_rot, n_l + len(rh)), dtype=int)
    rots = Rotation.random(n_rot, random_state=rng.integers(1e9)).as_matrix()
    for r in range(n_rot):
        R = rots[r]
        rl = lh @ R
        rr = rh @ (reflect @ R @ reflect)
        _, col_l = linear_sum_assignment(cdist(lh, rl))
        _, col_r = linear_sum_assignment(cdist(rh, rr))
        perms[r, :n_l] = col_l
        perms[r, n_l:] = col_r + n_l
    return perms


def spin_test(x, y, perms, method="spearman"):
    """Correlation between maps x and y and its two-sided spin p-value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    r_obs = _corr(x[ok], y[ok], method)
    null = np.empty(len(perms))
    for i, p in enumerate(perms):
        xs = x[p]
        m = ~np.isnan(xs) & ~np.isnan(y)
        null[i] = _corr(xs[m], y[m], method)
    p = (np.sum(np.abs(null) >= abs(r_obs)) + 1) / (len(null) + 1)
    return r_obs, p, null


def _corr(a, b, method):
    if method == "spearman":
        return spearmanr(a, b)[0]
    return np.corrcoef(a, b)[0, 1]
