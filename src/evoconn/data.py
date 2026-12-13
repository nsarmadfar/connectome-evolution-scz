"""Loading the open datasets used in this project.

Everything comes from two public sources:

* the ENIGMA Toolbox repository (Lariviere et al. 2021, Nature Methods), which ships
  group-level HCP connectomes, ENIGMA case-control summary statistics and the
  fsaverage5 surfaces/annotations I use for the spin test
* the Allen Human Brain Atlas, parcellated to the Desikan-Killiany atlas by the
  ENIGMA team (stable genes, r > 0.2)

Run ``scripts/get_data.sh`` first. It puts both into ``data/raw``.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ENIGMA = RAW / "ENIGMA" / "enigmatoolbox"
HCP = ENIGMA / "datasets" / "matrices" / "hcp_connectivity"


def region_labels():
    """68 Desikan-Killiany cortical regions, left hemisphere first (L_bankssts, ...)."""
    labels = pd.read_csv(HCP / "strucLabels_ctx.csv", header=None).values.ravel()
    return [str(x) for x in labels]


def load_sc():
    """Group structural connectome from HCP diffusion MRI (68 x 68, streamline based)."""
    return np.loadtxt(HCP / "strucMatrix_ctx.csv", delimiter=",")


def load_fc():
    """Group functional connectome from HCP resting-state fMRI (68 x 68, z-transformed r)."""
    return np.loadtxt(HCP / "funcMatrix_ctx.csv", delimiter=",")


def load_scz_thickness():
    """ENIGMA schizophrenia vs control cortical thickness (van Erp et al. 2018).

    Thickness was measured with FreeSurfer in each site. The values are Cohen's d,
    signed so that a larger number means more thinning in patients.
    Returns a Series indexed by region label.
    """
    f = ENIGMA / "datasets" / "summary_statistics" / "Schizophrenia_case-controls_CortThick.csv"
    d = pd.read_csv(f, sep=";").dropna(subset=["Structure"])
    names = d["Structure"].str.replace("_asy_thick.csv", "", regex=False)
    names = names.str.replace("_thickavg", "", regex=False)
    s = pd.Series(d["d_icv"].values, index=names)
    return s.reindex(region_labels())


def load_ahba():
    """Allen Human Brain Atlas expression, 68 cortical regions x ~15,600 genes."""
    g = pd.read_csv(RAW / "ahba_dk_stable_r0.2.csv", on_bad_lines="skip").set_index("label")
    return g.reindex(region_labels())


def scz_risk_genes():
    """Genes near the 108 schizophrenia GWAS loci (Ripke et al. 2014), as listed in the
    ENIGMA Toolbox. I read the list from the toolbox source so I do not retype it."""
    import ast
    src = (ENIGMA / "datasets" / "base.py").read_text()
    start = src.index('elif disorder == "schizophrenia":')
    block = src[start:src.index("elif", start + 10)]
    literal = block[block.index("{"):block.index("}") + 1]
    return sorted(ast.literal_eval(literal))


def sphere_centroids():
    """Centroid of every region on the fsaverage5 sphere, in region_labels() order.

    Used for the spin test. Left and right hemispheres are returned separately
    because they are rotated separately.
    """
    out = {}
    for hemi in ("lh", "rh"):
        sphere = nib.load(ENIGMA / "datasets" / "surfaces" / f"fsa5_sphere_{hemi}.gii")
        coords = sphere.darrays[0].data
        lab, _, names = nib.freesurfer.read_annot(
            ENIGMA / "permutation_testing" / "annot" / f"fsa5_{hemi}_aparc.annot")
        names = [n.decode() for n in names]
        cents = {}
        for i, n in enumerate(names):
            if n in ("unknown", "corpuscallosum"):
                continue
            c = coords[lab == i].mean(axis=0)
            cents[n] = c / np.linalg.norm(c)
        out[hemi] = cents
    labels = region_labels()
    lh = np.array([out["lh"][l[2:]] for l in labels if l.startswith("L_")])
    rh = np.array([out["rh"][l[2:]] for l in labels if l.startswith("R_")])
    return lh, rh


def surface_and_parcels(hemi):
    """fsaverage5 surface mesh plus a vertex -> region index map (for plotting)."""
    surf = nib.load(ENIGMA / "datasets" / "surfaces" / f"fsa5_{hemi}.gii")
    coords, faces = surf.darrays[0].data, surf.darrays[1].data
    lab, _, names = nib.freesurfer.read_annot(
        ENIGMA / "permutation_testing" / "annot" / f"fsa5_{hemi}_aparc.annot")
    names = [n.decode() for n in names]
    prefix = "L_" if hemi == "lh" else "R_"
    labels = region_labels()
    idx = np.full(lab.shape, -1)
    for i, n in enumerate(names):
        key = prefix + n
        if key in labels:
            idx[lab == i] = labels.index(key)
    return coords, faces, idx
