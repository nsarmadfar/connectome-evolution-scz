"""Runs the whole analysis and writes tables to results/ and figures to figures/.

    python scripts/run_analysis.py            # full run, about 5 minutes on a laptop
    python scripts/run_analysis.py --quick    # fewer permutations, for checking
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evoconn import crossspecies as cs  # noqa: E402
from evoconn import data, genes, network, spin  # noqa: E402
from evoconn.plotting import brain_map  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
N_SPIN = 1000 if args.quick else 10000
N_GENE = 1000 if args.quick else 10000
N_REP = 5 if args.quick else 30

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
out = {}

# ---------------------------------------------------------------- data
labels = data.region_labels()
sc, fc = data.load_sc(), data.load_fc()
thin = data.load_scz_thickness().values
expr = data.load_ahba()
risk = data.scz_risk_genes()
lh, rh = data.sphere_centroids()
perms = spin.spin_permutations(lh, rh, n_rot=N_SPIN, seed=1)

# a few sanity checks on the inputs before using them
assert sc.shape == fc.shape == (68, 68)
assert np.allclose(sc, sc.T) and np.allclose(fc, fc.T)
assert not np.isnan(thin).any()
out["sc_density"] = float((sc[np.triu_indices(68, 1)] > 0).mean())

# ---------------------------------------------------------------- 1. network
k = network.degree(sc)
hub = network.hubs(sc, top=0.15)
coupling = network.sc_fc_coupling(sc, fc)
lv, phi, phi_norm, p_rc = network.rich_club_weighted(sc, n_rand=200 if args.quick else 2000, seed=2)
out["hubs"] = [labels[i] for i in np.where(hub)[0]]
sig = (p_rc < 0.05) & (phi_norm > 1)
out["rich_club_k_range"] = [int(lv[sig].min()), int(lv[sig].max())] if sig.any() else None
out["rich_club_max_phi_norm"] = float(np.nanmax(phi_norm))

# ---------------------------------------------------------------- 2. maps vs schizophrenia thinning
rows = []
for name, m in [("degree (DWI)", k), ("SC-FC coupling (DWI + rs-fMRI)", coupling)]:
    r, p, _ = spin.spin_test(m, thin, perms)
    rows.append(dict(map=name, rho=r, p_spin=p))

risk_score, used = genes.gene_set_score(expr, risk)
r, p, _ = spin.spin_test(risk_score, thin, perms)
null_g = genes.random_gene_null(expr, len(used), thin, n_perm=N_GENE, seed=3)
p_gene = (np.sum(null_g >= r) + 1) / (len(null_g) + 1)
rows.append(dict(map=f"SCZ risk-gene expression ({len(used)} genes, AHBA)", rho=r,
                 p_spin=p, p_random_genes=p_gene))
out["n_risk_genes_in_ahba"] = len(used)

# hubs vs non-hubs, effect size in thinning
out["thinning_hubs_mean"] = float(thin[hub].mean())
out["thinning_nonhubs_mean"] = float(thin[~hub].mean())
maps = pd.DataFrame(rows)
maps.to_csv(RES / "maps_vs_scz_thinning.csv", index=False)

pd.DataFrame(dict(region=labels, degree=k, hub=hub, sc_fc_coupling=coupling,
                  scz_thinning_d=thin, scz_risk_gene_expression=risk_score)
             ).to_csv(RES / "regional_table.csv", index=False)

# ---------------------------------------------------------------- 3. cross-species method check
# Weak connections are missed more often than strong ones. Chimpanzee scans are
# fewer and noisier (often post-mortem or older scanners), so their range is lower.
P_H = cs.detection_probability(sc, 0.55, 0.95)
P_C = cs.detection_probability(sc, 0.45, 0.85)
P_FALSE = 0.05
sweep = []
for n_c in [5, 10, 20, 40]:
    for rep in range(N_REP):
        truth_c, planted = cs.plant_differences(sc, 30, 15, seed=100 + rep)
        sh = cs.simulate_subjects(sc > 0, 40, P_H, P_FALSE, seed=200 + rep)
        sch = cs.simulate_subjects(truth_c, n_c, P_C, P_FALSE, seed=300 + rep)
        for meth, called in [("consistency 60%", cs.consistency_difference(sh, sch, 0.6)),
                             ("Fisher + FDR", cs.fisher_difference(sh, sch)),
                             ("Fisher + FDR + rare in chimp", cs.fisher_and_absent(sh, sch))]:
            sweep.append(dict(n_chimp=n_c, rep=rep, method=meth, **cs.score(called, planted)))
sweep = pd.DataFrame(sweep)
sweep.to_csv(RES / "crossspecies_sweep.csv", index=False)
summ = sweep.groupby(["method", "n_chimp"])[["precision", "recall", "fp"]].mean().round(3)
summ.to_csv(RES / "crossspecies_summary.csv")

# ---------------------------------------------------------------- 4. end-to-end planted overlap
# Scenario A: human-specific edges planted only among the 20 most-thinned regions.
# Scenario B: planted anywhere. The full chain (detect -> count per region -> spin
# test against thinning) should find an overlap in A and not in B.
top = thin >= np.sort(thin)[-20]
e2e = []
for scen, cand in [("A: planted in high-thinning regions", top), ("B: planted at random", None)]:
    for rep in range(N_REP):
        truth_c, planted = cs.plant_differences(sc, 30, 15, candidates=cand, seed=400 + rep)
        sh = cs.simulate_subjects(sc > 0, 40, P_H, P_FALSE, seed=500 + rep)
        sch = cs.simulate_subjects(truth_c, 20, P_C, P_FALSE, seed=600 + rep)
        cnt = cs.regional_count(cs.fisher_and_absent(sh, sch))
        r, p, _ = spin.spin_test(cnt, thin, perms[:1000])
        e2e.append(dict(scenario=scen, rep=rep, rho=r, p_spin=p))
e2e = pd.DataFrame(e2e)
e2e.to_csv(RES / "end_to_end_planted.csv", index=False)
e2e_s = e2e.groupby("scenario").agg(mean_rho=("rho", "mean"),
                                    frac_p_below_005=("p_spin", lambda x: (x < 0.05).mean()))
e2e_s.to_csv(RES / "end_to_end_summary.csv")

# ---------------------------------------------------------------- figures
brain_map(thin, "Schizophrenia cortical thinning (ENIGMA, Cohen's d)", FIG / "scz_thinning.png",
          cmap="Reds", label="d (patients thinner)")
brain_map(k, "Degree in the HCP structural connectome", FIG / "degree.png", cmap="viridis",
          label="connections")
brain_map(coupling, "Structure-function coupling", FIG / "coupling.png", cmap="coolwarm",
          vmin=-0.6, vmax=0.6, label="Spearman rho, SC vs FC")
brain_map(risk_score, "Schizophrenia risk-gene expression (AHBA)", FIG / "risk_genes.png",
          cmap="PuOr_r", label="mean z")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, m, name, row in zip(ax, [k, coupling, risk_score],
                           ["degree", "SC-FC coupling", "risk-gene expression"],
                           maps.itertuples()):
    a.scatter(m, thin, s=18, c=np.where(hub, "C3", "C0"))
    a.set_title(f"{name}\nrho = {row.rho:.2f}, p_spin = {row.p_spin:.3f}", fontsize=10)
    a.set_xlabel(name)
ax[0].set_ylabel("SCZ thinning (d)")
fig.tight_layout()
fig.savefig(FIG / "maps_vs_thinning.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for meth, g in sweep.groupby("method"):
    m = g.groupby("n_chimp")[["precision", "recall"]].mean()
    ax[0].plot(m.index, m.recall, "o-", label=meth)
    ax[1].plot(m.index, m.precision, "o-", label=meth)
for a, t in zip(ax, ["recall (planted edges found)", "precision (calls that are real)"]):
    a.set_xlabel("chimpanzees scanned")
    a.set_title(t)
    a.set_ylim(0, 1.05)
ax[0].legend()
fig.tight_layout()
fig.savefig(FIG / "crossspecies_detection.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(lv, phi_norm, "k-")
ax.scatter(lv[sig], phi_norm[sig], c="C3", zorder=3, label="p < 0.05 (uncorrected)")
ax.axhline(1, ls="--", c="grey")
ax.set_xlabel("degree k")
ax.set_ylabel("normalised weighted rich-club coefficient")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "rich_club.png", dpi=130)
plt.close(fig)

out["maps"] = maps.to_dict(orient="records")
out["crossspecies"] = summ.reset_index().to_dict(orient="records")
out["end_to_end"] = e2e_s.reset_index().to_dict(orient="records")
(RES / "summary.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
