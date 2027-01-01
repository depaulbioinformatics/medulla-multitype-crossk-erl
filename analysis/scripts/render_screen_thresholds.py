"""Render BH and BY rank thresholds from the saved neuronal screen."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures/manuscript/Figure6_Neuronal_ERL_P_Values_BH_BY_Thresholds.png"
SOURCE = ROOT / "results/neuronal/inference/pairwise/all_pairs_inference_v2_M999.csv"
os.environ["MPLCONFIGDIR"] = str(ROOT / "results/figures/data/.matplotlib_cache")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    data = pd.read_csv(SOURCE)
    n_pairs = len(data)
    if n_pairs != 10_440 or [int(data[col].sum()) for col in
                            ("raw_reject_v2", "bh_reject_v2", "by_reject_v2")] != [1836, 242, 0]:
        raise AssertionError("Unexpected pair or selection counts in the saved screen")
    p = np.sort(data.conservative_erl_p_v2.to_numpy(float))
    ranks = np.arange(1, n_pairs + 1)
    bh = .05 * ranks / n_pairs
    by = bh / np.sum(1 / ranks)
    if p[241] != .001 or p[242] != .002:
        raise AssertionError("Unexpected p-values at the BH selection boundary")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, count in zip(axes, (n_pairs, 400)):
        interval = slice(0, count)
        ax.plot(ranks[interval], p[interval], color="#223f59", lw=1.5,
                label="sorted conservative ERL p")
        ax.plot(ranks[interval], bh[interval], color="#007f85", lw=1.3,
                label="BH: 0.05 × rank / 10,440")
        ax.plot(ranks[interval], by[interval], color="#d95f02", ls="--", lw=1.3,
                label="BY threshold")
        ax.set(xlabel="rank among 10,440 tested cluster pairs", ylabel="p-value",
               title="All tested pairs" if count == n_pairs else "BH selection boundary")
        ax.tick_params(labelsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].set_ylim(0, .0045)
    axes[1].axvline(242.5, color=".45", lw=.9, ls=":")
    axes[1].axhline(.001, color=".6", lw=.8, ls=":")
    axes[1].scatter([242, 243], [p[241], p[242]], color="#223f59", s=14, zorder=4)
    axes[1].annotate("242 at p=0.001;\n243rd at p=0.002",
                     xy=(243, .002), xytext=(268, .0032), fontsize=7,
                     arrowprops={"arrowstyle": "->", "color": ".35", "lw": .8})
    fig.suptitle("ERL screening and multiple-testing thresholds", fontsize=13, y=.98)
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.85, wspace=.23)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, facecolor="white")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
