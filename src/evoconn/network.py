"""Regional network measures on a group connectome."""

import numpy as np
from scipy.stats import spearmanr


def degree(sc):
    """Number of connections per region (binary degree)."""
    return (sc > 0).sum(axis=1)


def strength(sc):
    return sc.sum(axis=1)


def hubs(sc, top=0.15):
    """Boolean mask of the top fraction of regions by degree."""
    k = degree(sc)
    cut = np.quantile(k, 1 - top)
    return k >= cut


def rich_club(sc, k_levels=None, n_rand=100, seed=0):
    """Rich-club coefficient phi(k), normalised against degree-preserving random graphs.

    phi(k) = density among regions with degree > k. phi_norm > 1 means high-degree
    regions are more connected to each other than chance (van den Heuvel & Sporns 2011).
    Randomisation: Maslov-Sneppen edge swaps, 10 swaps per edge.
    """
    a = (sc > 0).astype(int)
    np.fill_diagonal(a, 0)
    k = a.sum(1)
    if k_levels is None:
        k_levels = np.arange(1, k.max())
    phi = _phi(a, k, k_levels)
    rng = np.random.default_rng(seed)
    rand = np.array([_phi(r, r.sum(1), k_levels) for r in
                     (_rewire(a, rng) for _ in range(n_rand))])
    with np.errstate(invalid="ignore", divide="ignore"):
        phi_norm = phi / np.nanmean(rand, axis=0)
    p = (rand >= phi).mean(axis=0)
    return k_levels, phi, phi_norm, p


def rich_club_weighted(sc, k_levels=None, n_rand=1000, seed=0):
    """Weighted rich-club coefficient (Opsahl et al. 2008).

    For regions with degree > k: the total weight of their connections to each other,
    divided by the sum of the same number of strongest connections in the whole
    network. The null keeps the wiring and shuffles the weights over the existing
    connections. The binary version is close to 1 at every level for this dense
    68-region network, so the weighted one is more informative here.
    """
    w = sc.copy()
    np.fill_diagonal(w, 0)
    k = (w > 0).sum(1)
    if k_levels is None:
        k_levels = np.arange(1, k.max())
    iu = np.triu_indices_from(w, 1)
    vals = w[iu]
    present = vals > 0
    phi = _phi_w(w, k, k_levels, np.sort(vals[present])[::-1])
    rng = np.random.default_rng(seed)
    rand = np.empty((n_rand, len(k_levels)))
    for r in range(n_rand):
        v = vals.copy()
        v[present] = rng.permutation(v[present])
        wr = np.zeros_like(w)
        wr[iu] = v
        wr = wr + wr.T
        rand[r] = _phi_w(wr, k, k_levels, np.sort(v[present])[::-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        phi_norm = phi / rand.mean(axis=0)
    p = (np.sum(rand >= phi, axis=0) + 1) / (n_rand + 1)
    keep = ~np.isnan(phi)
    return k_levels[keep], phi[keep], phi_norm[keep], p[keep]


def _phi_w(w, k, levels, ranked):
    out = []
    for lv in levels:
        m = k > lv
        sub = w[np.ix_(m, m)]
        e = int((sub > 0).sum() // 2)
        out.append(sub.sum() / 2 / ranked[:e].sum() if e > 0 else np.nan)
    return np.array(out)


def _phi(a, k, levels):
    out = []
    for lv in levels:
        m = k > lv
        n = m.sum()
        out.append(a[np.ix_(m, m)].sum() / (n * (n - 1)) if n > 1 else np.nan)
    return np.array(out)


def _rewire(a, rng, swaps_per_edge=10):
    a = a.copy()
    iu = np.array(np.triu_indices_from(a, 1)).T
    edges = [tuple(e) for e in iu if a[e[0], e[1]]]
    n_swaps = swaps_per_edge * len(edges)
    for _ in range(n_swaps):
        i, j = rng.choice(len(edges), 2, replace=False)
        (a1, b1), (a2, b2) = edges[i], edges[j]
        if rng.random() < 0.5:
            a2, b2 = b2, a2
        if len({a1, b1, a2, b2}) < 4 or a[a1, b2] or a[a2, b1]:
            continue
        a[a1, b1] = a[b1, a1] = a[a2, b2] = a[b2, a2] = 0
        a[a1, b2] = a[b2, a1] = a[a2, b1] = a[b1, a2] = 1
        edges[i], edges[j] = (a1, b2), (a2, b1)
    return a


def sc_fc_coupling(sc, fc):
    """Structure-function coupling per region.

    For each region, the Spearman correlation between its structural connections and
    its functional connections, using only the regions it is structurally connected to
    (as in Baum et al. 2020). High values: function follows anatomy closely.
    """
    n = sc.shape[0]
    out = np.full(n, np.nan)
    for i in range(n):
        m = sc[i] > 0
        m[i] = False
        if m.sum() >= 5:
            out[i] = spearmanr(sc[i, m], fc[i, m])[0]
    return out
