"""Plot observed MERFISH pair coordinates, cross-K curves, and coverage."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
OUT = ANALYSIS.parent / "results/figures/manuscript"
os.environ["MPLCONFIGDIR"] = str(ANALYSIS.parent / "results/figures/data/.matplotlib_cache")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

NAME = "Figure7_Neuronal_Geometry_CrossK_Coverage"
SOURCES = {
    "coordinates": ANALYSIS.parent / "results/figures/panels/observed_soma_coordinates.csv",
    "curves": ANALYSIS.parent / "results/figures/panels/directional_coverage.csv",
    "screen": ANALYSIS.parent / "results/neuronal/inference/pairwise/all_pairs_inference_v2_M999.csv",
}
UPSTREAM = {
    "neurons": ANALYSIS.parent / "data/medullary_neurons_with_cluster_labels.csv",
    "curve_archive": ANALYSIS.parent / "results/neuronal/inference/arrays/all_pairs_curves_envelopes_v2_M999.npz",
}
BLUE, ORANGE = "#1f77b4", "#d95f02"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_path(path: Path) -> str:
    return path.relative_to(ANALYSIS.parent).as_posix()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.titlesize": 16, "axes.labelsize": 14,
                         "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
    coordinates = pd.read_csv(SOURCES["coordinates"])
    curves = pd.read_csv(SOURCES["curves"])
    screen = pd.read_csv(SOURCES["screen"])
    all_xyz = coordinates.loc[coordinates.cluster_A.eq(3) &
                              coordinates.cluster_B.isin((15, 51)),
                              ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
    lower, upper = all_xyz.min(axis=0), all_xyz.max(axis=0)
    middle = (lower + upper) / 2
    side = float((upper - lower).max()) * 1.06
    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=(1.22, 1, 1),
                          left=.065, right=.98, top=.95, bottom=.12,
                          wspace=.34, hspace=.39)
    for row, target in enumerate((15, 51)):
        c = coordinates.loc[coordinates.cluster_A.eq(3) &
                            coordinates.cluster_B.eq(target)]
        a = c.loc[c.population.eq("A"), ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        b = c.loc[c.population.eq("B"), ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        assert len(a) == 637 and len(b) == (21 if target == 15 else 184)
        cv = curves.loc[curves.cluster_A.eq(3) & curves.cluster_B.eq(target)].sort_values("radius_mm")
        assert len(cv) == 20 and np.all(np.diff(cv.radius_mm) > 0)
        result = screen.loc[screen.cluster_A.eq(3) & screen.cluster_B.eq(target)].iloc[0]
        assert result.bh_reject_v2 and result.conservative_erl_p_v2 == .001
        ax = fig.add_subplot(gs[row, 0], projection="3d")
        ax.scatter(*a.T, s=8, color=BLUE, alpha=.58, depthshade=False,
                   label=f"3 (n={len(a)})")
        ax.scatter(*b.T, s=13, color=ORANGE, alpha=.82, depthshade=False,
                   label=f"{target} (n={len(b)})")
        ax.set(xlim=(middle[0]-side/2, middle[0]+side/2),
               ylim=(middle[1]-side/2, middle[1]+side/2),
               zlim=(middle[2]-side/2, middle[2]+side/2))
        ax.set_box_aspect((1, 1, 1), zoom=1.17)
        ax.view_init(elev=22, azim=-60)
        ax.set_xlabel("x (mm)", fontsize=13, labelpad=-5)
        ax.set_ylabel("y (mm)", fontsize=13, labelpad=-5)
        ax.set_zlabel("z (mm)", fontsize=13, labelpad=-5)
        ax.tick_params(labelsize=11.5, pad=-2)
        ax.locator_params(nbins=3)
        ax.set_title(f"3→{target}: soma positions", fontsize=15, pad=3)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax = fig.add_subplot(gs[row, 1])
        ax.plot(cv.radius_mm, cv.centered_crossk, color="#223f59", lw=2)
        ax.axhline(0, color=".45", ls="--", lw=.9)
        ax.axvline(.1051483645, color=".5", ls=":", lw=.8)
        ax.set(xlabel="radius (mm)", ylabel="centered cross-K (mm³)",
               title="Centered cross-K")
        ax.tick_params(labelsize=12.5)
        ax = fig.add_subplot(gs[row, 2])
        ax.plot(cv.radius_mm, cv.proximity_A_to_B, color=BLUE, lw=1.8,
                label=f"3→{target}")
        ax.plot(cv.radius_mm, cv.proximity_B_to_A, color=ORANGE, lw=1.8,
                label=f"{target}→3")
        ax.axvline(.1051483645, color=".5", ls=":", lw=.8)
        ax.set(xlabel="radius (mm)", ylabel="source fraction covered",
               ylim=(-.02, 1.04), title="Directional coverage")
        ax.legend(loc="lower right", frameon=False, fontsize=12)
        ax.tick_params(labelsize=12.5)
    handles = [Line2D([0], [0], color=".45", lw=.9, ls="--", label="Centered cross-K = 0"),
               Line2D([0], [0], color=".5", lw=.8, ls=":", label="r = 0.1051 mm")]
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(.5, .024),
               frameon=False, fontsize=12)
    png = OUT / f"{NAME}.png"
    fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)
    with Image.open(png) as im:
        assert im.width > im.height and min(im.info["dpi"]) >= 599
    record = {"figure": NAME, "status": "rendered from computed coordinates, curves, and pairwise inference",
              "png": project_path(png),
              "png_sha256": sha(png),
              "numeric_sources": {key: {"path": project_path(path), "sha256": sha(path)}
                                  for key, path in SOURCES.items()},
              "upstream_sources": {key: {"path": project_path(path), "sha256": sha(path)}
                                   for key, path in UPSTREAM.items()},
              "renderer": project_path(Path(__file__).resolve())}
    (OUT / f"{NAME}_PROVENANCE.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Rendered {NAME} from neuronal coordinates, curves, and pairwise inference")


if __name__ == "__main__":
    main()
