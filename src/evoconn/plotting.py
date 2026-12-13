"""Plot a regional map on the fsaverage5 cortical surface with matplotlib only."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .data import surface_and_parcels


def _draw(ax, hemi, values, cmap, norm, view):
    coords, faces, idx = surface_and_parcels(hemi)
    vert_vals = np.where(idx >= 0, values[np.clip(idx, 0, None)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # medial wall faces have no value
        face_vals = np.nanmean(vert_vals[faces], axis=1)
    tri = coords[faces]
    # simple lighting so the folds are visible
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    azim = {"lateral": 180 if hemi == "lh" else 0, "medial": 0 if hemi == "lh" else 180}[view]
    light = np.array([np.cos(np.radians(azim)), np.sin(np.radians(azim)), 0.4])
    shade = 0.55 + 0.45 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    rgba = cmap(norm(np.nan_to_num(face_vals, nan=norm.vmin)))
    rgba[np.isnan(face_vals)] = (0.8, 0.8, 0.8, 1)
    rgba[:, :3] *= shade[:, None]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=rgba, edgecolor=rgba,
                                         linewidth=0.1))
    mid = (coords.max(0) + coords.min(0)) / 2
    lim = (coords.max(0) - coords.min(0)).max() / 2 * 0.62
    ax.set_xlim(mid[0] - lim, mid[0] + lim)
    ax.set_ylim(mid[1] - lim, mid[1] + lim)
    ax.set_zlim(mid[2] - lim, mid[2] + lim)
    ax.view_init(elev=0, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.axis("off")


def brain_map(values, title, fname, cmap="viridis", vmin=None, vmax=None, label=""):
    values = np.asarray(values, float)
    cmap = plt.get_cmap(cmap)
    norm = colors.Normalize(vmin=np.nanmin(values) if vmin is None else vmin,
                            vmax=np.nanmax(values) if vmax is None else vmax)
    n_l = 34
    full = np.full(68, np.nan)
    full[:] = values
    fig = plt.figure(figsize=(12, 3.4))
    for k, (hemi, view) in enumerate([("lh", "lateral"), ("lh", "medial"),
                                      ("rh", "medial"), ("rh", "lateral")]):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        _draw(ax, hemi, full, cmap, norm, view)
    cax = fig.add_axes([0.35, 0.08, 0.3, 0.04])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                 label=label)
    fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.15, wspace=0)
    fig.savefig(fname, dpi=130)
    plt.close(fig)
