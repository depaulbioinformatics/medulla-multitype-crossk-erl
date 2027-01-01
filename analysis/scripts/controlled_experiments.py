"""Generate controlled patterns and compare spatial reference models.

The default run is a technical pilot with coarse Monte Carlo resolution. The
full profile uses 999 simulations and 500 edge samples per reference model.
Outputs are written under results/controlled/single_realization/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

ANALYSIS = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ANALYSIS.parent / "results/controlled/single_realization"
os.environ["MPLCONFIGDIR"] = str(OUTPUT_ROOT / ".matplotlib_cache")
sys.path.insert(0, str(ANALYSIS))

import numpy as np  # noqa: E402
from brainstem_patterns.estimators import ball_volume, cross_k  # noqa: E402
from brainstem_patterns.null_compare import LABEL_SEED_OFFSET  # noqa: E402
from brainstem_patterns.nulls import random_label_envelope, random_shift_envelope  # noqa: E402
from brainstem_patterns.overlap_family import compact_b_at, gaussian_pair_at_separation, multi_lobe_a  # noqa: E402
from brainstem_patterns.toys import make_toy_suite  # noqa: E402
from brainstem_patterns.reference_checks import reference_erl  # noqa: E402
from brainstem_patterns.windows import Cuboid, t_grid  # noqa: E402


@dataclass
class Case:
    name: str
    family: str
    a: np.ndarray
    b: np.ndarray
    window: Cuboid
    generator: str
    parameters: dict


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cases(seed: int, n_points: int, include_extended: bool) -> list[Case]:
    suite = make_toy_suite(n_points=n_points, sigma=.55, box=10., seed=seed)
    selected = [Case(name=item.name, family="toy_suite", a=item.coords_a,
                     b=item.coords_b, window=item.window,
                     generator="brainstem_patterns.toys.make_toy_suite",
                     parameters=dict(seed=seed, n_points=n_points, sigma=.55, box=10.))
                for item in suite]
    if include_extended:
        unequal = gaussian_pair_at_separation(
            separation_in_sigma=0., n_points=n_points, sigma_a=.55,
            sigma_b=1.10, box=10., seed=seed)
        selected.append(Case(name="unequal_spread", family="gaussian_pair",
                             a=unequal.coords_a, b=unequal.coords_b,
                             window=unequal.window,
                             generator="brainstem_patterns.overlap_family.gaussian_pair_at_separation",
                             parameters=dict(seed=seed, n_points=n_points,
                                             separation_in_sigma=0., sigma_a=.55,
                                             sigma_b=1.10, box=10.)))
        a, window = multi_lobe_a(n_points=n_points, sigma=.45, box=10.,
                                 seed=seed, lobe_offset=1.6)
        target_seed = seed + 1  # The multilobe cases use consecutive focal and target seeds.
        for placement in ("between", "in_one_lobe", "beside", "separated"):
            b = compact_b_at(placement, window, n_points=n_points, sigma=.45,
                             box=10., seed=target_seed, lobe_offset=1.6)
            selected.append(Case(name=f"multilobe_{placement}", family="multilobe",
                                 a=a, b=b, window=window,
                                 generator="brainstem_patterns.overlap_family.multi_lobe_a/compact_b_at",
                                 parameters=dict(seed_a=seed, seed_b=target_seed,
                                                 n_points=n_points, sigma=.45,
                                                 lobe_offset=1.6, box=10.,
                                                 placement=placement)))
    return selected


def run_case(case: Case, case_index: int, n_simulations: int,
             edge_samples: int, base_seed: int, output: Path) -> tuple[list[dict], list[dict], dict]:
    if not case.window.contains(case.a).all() or not case.window.contains(case.b).all():
        raise ValueError(f"Out-of-window points in {case.name}")
    if len(case.a) != len(case.b):
        raise ValueError(f"Counts unexpectedly differ in {case.name}")
    radii = t_grid(case.window, n_distances=20)
    shift_seed = base_seed + 100 * case_index
    label_seed = shift_seed + LABEL_SEED_OFFSET
    observed = cross_k(case.a, case.b, radii, case.window,
                       edge=True, n_mc=edge_samples, seed=shift_seed)
    shift = random_shift_envelope(case.a, case.b, radii, case.window,
                                  n_shifts=n_simulations, seed=shift_seed,
                                  edge=True, n_mc=edge_samples)
    if not np.allclose(observed, shift["observed"], atol=1e-12):
        raise AssertionError("Shift and direct observed estimators disagree")
    label = random_label_envelope(case.a, case.b, radii, case.window,
                                  n_perms=n_simulations, seed=label_seed,
                                  edge=True, n_mc=edge_samples)
    # Each reference test uses the observed curve computed with its own edge
    # seed. This preserves the exact statistic and Monte Carlo edge setup
    # returned by that null routine.
    results, curves = [], []
    for model, seed, model_observed, sims in (
            ("toroidal_shift", shift_seed, shift["observed"], shift["sims"]),
            ("random_label", label_seed, label["observed"], label["sims"])):
        if sims.shape != (n_simulations, len(radii)):
            raise AssertionError(f"Unexpected {model} array shape")
        ranked = reference_erl(np.vstack([model_observed, sims]))
        p_conservative = float(ranked["upper"][0])
        p_ordering = float(ranked["scores"][0])
        result = dict(configuration=case.name, family=case.family,
                      reference_model=model, n_A=len(case.a), n_B=len(case.b),
                      n_simulations=n_simulations, total_curves=n_simulations+1,
                      edge_samples=edge_samples, generator_seed=base_seed,
                      null_seed=seed, radius_count=len(radii),
                      radius_min=float(radii[0]), radius_max=float(radii[-1]),
                      erl_ordering_score=p_ordering,
                      conservative_erl_p=p_conservative,
                      conservative_reject_005=bool(p_conservative <= .05),
                      mean_centered_cross_k=float(np.mean(model_observed-ball_volume(radii))),
                      inferential_status="pilot" if n_simulations < 999 else "full_profile")
        results.append(result)
        mean_simulation = sims.mean(axis=0)
        for radius, k_obs, k_mean in zip(radii, model_observed, mean_simulation):
            curves.append(dict(configuration=case.name, reference_model=model,
                               radius_synthetic_units=float(radius),
                               observed_cross_k=float(k_obs),
                               observed_centered_cross_k=float(k_obs-ball_volume(radius)),
                               mean_simulated_cross_k=float(k_mean),
                               observed_minus_simulation_mean=float(k_obs-k_mean)))
    target = output / f"{case.name}_curves.npz"
    np.savez_compressed(target, radii=radii, observed=observed,
                        label_observed=label["observed"],
                        shift_simulations=shift["sims"], label_simulations=label["sims"],
                        coords_a=case.a, coords_b=case.b,
                        window_lower=case.window.lower_corner,
                        window_upper=case.window.upper_corner)
    manifest = dict(configuration=case.name, family=case.family,
                    generator=case.generator, parameters=json.dumps(case.parameters, sort_keys=True),
                    n_A=len(case.a), n_B=len(case.b),
                    window_lower=json.dumps(case.window.lower_corner.tolist()),
                    window_upper=json.dumps(case.window.upper_corner.tolist()),
                    radius_count=len(radii), n_simulations=n_simulations,
                    edge_samples=edge_samples, shift_seed=shift_seed,
                    label_seed=label_seed, saved_arrays=str(target.relative_to(ANALYSIS.parent)),
                    saved_arrays_sha256=sha(target),
                    status="pilot" if n_simulations < 999 else "full_profile")
    return results, curves, manifest


def run(profile: str = "pilot", include_extended: bool = False,
        n_points: int = 80, seed: int = 42) -> dict:
    if profile not in {"pilot", "full"}:
        raise ValueError("profile must be pilot or full")
    n_simulations, edge_samples = (39, 200) if profile == "pilot" else (999, 500)
    variant = "all_12" if include_extended else "core_7"
    output = OUTPUT_ROOT / f"{profile}_{variant}_seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    all_results, all_curves, manifest = [], [], []
    selected = cases(seed, n_points, include_extended)
    for index, case in enumerate(selected):
        results, curves, record = run_case(case, index, n_simulations,
                                            edge_samples, seed, output)
        all_results.extend(results); all_curves.extend(curves); manifest.append(record)
        print(f"{case.name}: shift p={results[0]['conservative_erl_p']:.3f}, "
              f"label p={results[1]['conservative_erl_p']:.3f}", flush=True)
    write_csv(output / "experiment_results.csv", all_results)
    write_csv(output / "curve_results.csv", all_curves)
    write_csv(output / "case_manifest.csv", manifest)
    sources = [ANALYSIS / "brainstem_patterns/toys.py", ANALYSIS / "brainstem_patterns/overlap_family.py",
               ANALYSIS / "brainstem_patterns/estimators.py", ANALYSIS / "brainstem_patterns/nulls.py",
               ANALYSIS / "brainstem_patterns/reference_checks.py"]
    summary = dict(profile=profile, status="pilot" if profile == "pilot"
                   else "full_profile_complete",
                   configurations=len(selected), reference_model_runs=len(all_results),
                   n_simulations_per_model=n_simulations, edge_samples=edge_samples,
                   n_points_per_population=n_points, generator_seed=seed,
                   radius_count=20, spatial_units="synthetic generator units, not tissue millimetres",
                   output_root=str(output.relative_to(ANALYSIS.parent)),
                   original_source_fingerprints={str(p.relative_to(ANALYSIS.parent)): sha(p) for p in sources},
                   caveats=["Random labelling and toroidal shifting test different hypotheses.",
                            "Centered sign is relative to ball volume, not shift significance."])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--include-extended", action="store_true")
    parser.add_argument("--n-points", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.profile, args.include_extended, args.n_points, args.seed), indent=2))
