"""Regional expression of a gene set from the Allen Human Brain Atlas."""

import numpy as np
from scipy.stats import spearmanr


def zscore_genes(expr):
    """z-score every gene across regions, so each gene counts equally."""
    return (expr - expr.mean()) / expr.std(ddof=0)


def gene_set_score(expr, genes):
    """Mean z-scored expression of the genes in the set that the atlas has.
    Returns (score per region, list of genes used)."""
    used = [g for g in genes if g in expr.columns]
    z = zscore_genes(expr[used])
    return z.mean(axis=1).values, used


def random_gene_null(expr, n_genes, target, n_perm=5000, seed=0):
    """Correlation of the target map with the score of random gene sets of the same
    size. This asks whether the risk genes are special, or whether any random set of
    brain genes would follow the target map just as well."""
    rng = np.random.default_rng(seed)
    z = zscore_genes(expr).values
    # two right-hemisphere regions have no tissue samples in the atlas; leave them out
    ok = ~np.isnan(target) & ~np.isnan(z).all(axis=1)
    null = np.empty(n_perm)
    for i in range(n_perm):
        cols = rng.choice(z.shape[1], n_genes, replace=False)
        s = np.nanmean(z[ok][:, cols], axis=1)
        null[i] = spearmanr(s, target[ok])[0]
    return null
