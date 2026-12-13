"""Finding connections that one species has and the other lacks.

Idea from van den Heuvel et al. (2019, Brain): build a group connectome per species
on the same atlas, then call a connection human-specific when it is reliably
present in humans and reliably absent in chimpanzees.

Chimpanzee diffusion MRI is not openly available in a form I could use here, so I
test the method on simulated subjects. The human "truth" is the real HCP group
connectome. The chimpanzee truth is the same network with a set of planted
differences. Every simulated subject then misses some true connections and gains
some false ones, like real tractography does. Because I know which differences I
planted, I can measure how many each method finds and how many it invents.
"""

import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests


def plant_differences(truth_h, n_human_specific=30, n_chimp_specific=15,
                      candidates=None, seed=0):
    """Make a chimpanzee truth network from the human one.

    Removes ``n_human_specific`` human edges (so they become human-specific) and adds
    ``n_chimp_specific`` new ones. ``candidates`` is an optional boolean region mask:
    removed edges are drawn only among edges touching those regions.
    """
    rng = np.random.default_rng(seed)
    a = (truth_h > 0).astype(int)
    np.fill_diagonal(a, 0)
    iu = np.triu_indices_from(a, 1)
    present = [(i, j) for i, j in zip(*iu) if a[i, j]]
    if candidates is not None:
        present = [(i, j) for i, j in present if candidates[i] or candidates[j]]
    absent = [(i, j) for i, j in zip(*iu) if not a[i, j]]
    rem = [present[k] for k in rng.choice(len(present), n_human_specific, replace=False)]
    add = [absent[k] for k in rng.choice(len(absent), n_chimp_specific, replace=False)]
    c = a.copy()
    for i, j in rem:
        c[i, j] = c[j, i] = 0
    for i, j in add:
        c[i, j] = c[j, i] = 1
    planted_h = np.zeros_like(a, bool)
    for i, j in rem:
        planted_h[i, j] = planted_h[j, i] = True
    return c, planted_h


def detection_probability(weights, low, high):
    """Per-edge chance that tractography finds a true connection.

    Strong (dense) connections are found almost every time, weak ones often get
    missed. I scale linearly with the rank of the edge weight between ``low`` and
    ``high``. Edges with no human weight (new chimpanzee edges) get the middle value.
    """
    w = np.asarray(weights, float)
    iu = np.triu_indices_from(w, 1)
    v = w[iu]
    p = np.full(v.shape, (low + high) / 2)
    pos = v > 0
    ranks = v[pos].argsort().argsort() / max(pos.sum() - 1, 1)
    p[pos] = low + (high - low) * ranks
    out = np.zeros_like(w)
    out[iu] = p
    return out + out.T


def simulate_subjects(truth, n_subjects, p_detect=0.85, p_false=0.05, seed=0):
    """Binary connectomes for n subjects: each true edge is found with p_detect
    (a number, or a matrix from detection_probability), each absent edge shows up
    as a false positive with p_false."""
    rng = np.random.default_rng(seed)
    n = truth.shape[0]
    iu = np.triu_indices(n, 1)
    t = truth[iu].astype(bool)
    if np.ndim(p_detect) == 2:
        p_detect = np.asarray(p_detect)[iu]
    out = np.zeros((n_subjects, n, n), dtype=np.int8)
    for s in range(n_subjects):
        r = rng.random(t.size)
        e = np.where(t, r < p_detect, r < p_false)
        out[s][iu] = e
        out[s] = out[s] + out[s].T
    return out


def consistency_difference(subj_h, subj_c, thr=0.6):
    """Simple approach: keep edges found in >= thr of subjects in each species,
    then call human-specific what is in the human group map but not the chimp one."""
    gh = subj_h.mean(0) >= thr
    gc = subj_c.mean(0) >= thr
    return gh & ~gc


def fisher_difference(subj_h, subj_c, alpha=0.05):
    """Per-edge Fisher exact test on how often the edge is found in each species,
    one-sided (more often in humans), Benjamini-Hochberg FDR over all edges."""
    n = subj_h.shape[1]
    iu = np.triu_indices(n, 1)
    kh = subj_h.sum(0)[iu]
    kc = subj_c.sum(0)[iu]
    nh, nc = len(subj_h), len(subj_c)
    p = np.array([fisher_exact([[a, nh - a], [b, nc - b]], alternative="greater")[1]
                  for a, b in zip(kh, kc)])
    rej = multipletests(p, alpha=alpha, method="fdr_bh")[0]
    out = np.zeros((n, n), bool)
    out[iu] = rej
    return out | out.T


def fisher_and_absent(subj_h, subj_c, alpha=0.05, max_chimp=0.25):
    """Fisher + FDR, and on top of that the edge must be rare in chimpanzees
    (found in fewer than ``max_chimp`` of them).

    Why: if chimp scans simply find fewer connections (lower data quality), the
    Fisher test alone starts calling shared connections "human-specific" once the
    sample is large enough to see that quality gap. Asking that the edge is close to
    absent in chimps separates "missing" from "harder to see"."""
    return fisher_difference(subj_h, subj_c, alpha) & (subj_c.mean(0) < max_chimp)


def score(called, planted):
    iu = np.triu_indices_from(planted, 1)
    c, t = called[iu], planted[iu]
    tp = int((c & t).sum())
    fp = int((c & ~t).sum())
    fn = int((~c & t).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall)


def regional_count(edges):
    """How many human-specific connections each region takes part in."""
    return edges.sum(axis=1)
