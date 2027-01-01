"""Plot controlled ERL envelopes from computed Monte Carlo curves.

No new point patterns or randomizations are generated. The conservative ERL
ranking and central envelope are recomputed from each saved 1000-curve ensemble.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
SOURCE = ANALYSIS.parent / "results/controlled/single_realization/full_all_12_seed_42"
OUT = ANALYSIS.parent / "results/figures/manuscript"
os.environ["MPLCONFIGDIR"] = str(ANALYSIS.parent / "results/figures/data/.matplotlib_cache")
sys.path.insert(0, str(ANALYSIS))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from brainstem_patterns.estimators import ball_volume  # noqa: E402
from brainstem_patterns.reference_checks import reference_erl  # noqa: E402

NAME = "Figure4_Controlled_Reference_Model_Global_Envelopes"
CASES = (("clustered_colocated", "Shared compact concentration"),
         ("separated", "Separated compact concentrations"))
MODELS = (("toroidal_shift", "Toroidal random shift", "shift_simulations", "observed"),
          ("random_label", "Random labelling", "label_simulations", "label_observed"))
BLUE, ORANGE = "#1f77b4", "#d95f02"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_path(path: Path) -> str:
    return path.relative_to(ANALYSIS.parent).as_posix()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expected = pd.read_csv(SOURCE / "experiment_results.csv")
    fig = plt.figure(figsize=(13.4, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=(1.08, 1.05, 1.05),
                          left=.045, right=.98, top=.89, bottom=.13,
                          wspace=.24, hspace=.42)
    rows = []
    source_hashes = {}
    for row, (name, label) in enumerate(CASES):
        source = SOURCE / f"{name}_curves.npz"
        source_hashes[project_path(source)] = sha(source)
        with np.load(source) as z:
            radii = z["radii"]
            a, b = z["coords_a"], z["coords_b"]
            reference = ball_volume(radii)
            ax = fig.add_subplot(gs[row, 0], projection="3d")
            ax.scatter(*a.T, s=9, alpha=.72, color=BLUE, depthshade=False,
                       label="A (n=80)")
            ax.scatter(*b.T, s=9, alpha=.72, color=ORANGE, depthshade=False,
                       label="B (n=80)")
            for points, mark in ((a, "x"), (b, "+")):
                centroid = points.mean(axis=0)
                artist = ax.scatter(*centroid, marker=mark, s=105, color="black",
                                    linewidth=2.2, depthshade=False)
                artist.set_path_effects([pe.withStroke(linewidth=3.8, foreground="white")])
            ax.set(xlim=(0, 10), ylim=(0, 10), zlim=(0, 10))
            ax.set_box_aspect((1, 1, 1), zoom=1.24)
            ax.view_init(elev=21, azim=-58)
            ax.set_xlabel("x", labelpad=-8)
            ax.set_ylabel("y", labelpad=-8)
            ax.set_zlabel("z", labelpad=-8)
            ax.tick_params(labelsize=7, pad=-3)
            ax.locator_params(nbins=3)
            ax.set_title(f"{label}\nA = B = 80", fontsize=10, pad=2)
            ax.legend(loc="upper left", frameon=False, fontsize=7)
            bounds = []
            for col, (model, model_label, sim_key, observed_key) in enumerate(MODELS, 1):
                observed = z[observed_key]
                simulations = z[sim_key]
                assert simulations.shape == (999, 20)
                result = reference_erl(np.vstack((observed, simulations)))
                actual_p = float(result["upper"][0])
                saved_p = float(expected.loc[expected.configuration.eq(name) &
                                             expected.reference_model.eq(model),
                                             "conservative_erl_p"].iloc[0])
                assert abs(actual_p - saved_p) < 1e-12
                mean = simulations.mean(axis=0) - reference
                lo, hi = result["lo"] - reference, result["hi"] - reference
                observed_centered = observed - reference
                bounds.extend((lo, hi, observed_centered))
                ax = fig.add_subplot(gs[row, col])
                ax.fill_between(radii, lo, hi, color="#b9d7e8", alpha=.68,
                                label="ERL global envelope")
                ax.plot(radii, mean, color="#007f85", lw=1.6,
                        label="Reference mean")
                ax.plot(radii, observed_centered, color="#1b2935", lw=1.9,
                        label="Observed centered cross-K")
                ax.axhline(0, color="#777777", lw=.85, ls="--",
                           label="Ball-volume zero")
                ax.set(xlabel="radius (synthetic units)",
                       ylabel="centered cross-K (units³)",
                       title=f"{model_label}; conservative ERL p = {actual_p:.3f}")
                ax.tick_params(labelsize=8)
                ax.grid(axis="y", color=".92", lw=.5)
                for j, radius in enumerate(radii):
                    rows.append(dict(configuration=name, reference_model=model,
                                     radius_synthetic_units=float(radius),
                                     observed_centered_crossk=float(observed_centered[j]),
                                     reference_mean_centered_crossk=float(mean[j]),
                                     erl_lower_centered_crossk=float(lo[j]),
                                     erl_upper_centered_crossk=float(hi[j]),
                                     conservative_erl_p=actual_p,
                                     retained_curves=int(result["retained"].sum())))
            bottom, top = min(x.min() for x in bounds), max(x.max() for x in bounds)
            pad = .06 * (top - bottom)
            for ax in fig.axes[-2:]:
                ax.set_ylim(bottom - pad, top + pad)
    fig.suptitle("The homogeneous zero reference and randomized whole-curve tests answer different questions",
                 fontsize=14, y=.975)
    handles = [Line2D([0], [0], color="black", marker="x", linestyle="", label="Sample centroid A"),
               Line2D([0], [0], color="black", marker="+", linestyle="", label="Sample centroid B"),
               Line2D([0], [0], color="#1b2935", lw=1.9, label="Observed centered cross-K"),
               Line2D([0], [0], color="#007f85", lw=1.6, label="Reference mean"),
               Line2D([0], [0], color="#b9d7e8", lw=6, label="ERL global envelope"),
               Line2D([0], [0], color="#777777", lw=.85, ls="--", label="Ball-volume zero")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .016),
               ncol=4, frameon=False, fontsize=8)
    png = OUT / f"{NAME}.png"
    fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)
    panel = ANALYSIS.parent / "results/figures/data" / f"{NAME}_panel_data.csv"
    panel.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(panel, index=False)
    with Image.open(png) as im:
        assert im.width > im.height and min(im.info["dpi"]) >= 599
    record = {"figure": NAME, "status": "rendered from controlled reference ensembles",
              "png": project_path(png), "panel_data": project_path(panel),
              "png_sha256": sha(png),
              "panel_data_sha256": sha(panel), "source_hashes": source_hashes,
              "inference_source": project_path(ANALYSIS / "brainstem_patterns/reference_checks.py"),
              "renderer": project_path(Path(__file__).resolve())}
    (OUT / f"{NAME}_PROVENANCE.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Rendered {NAME}: {len(rows)} checked panel rows")


if __name__ == "__main__":
    main()
