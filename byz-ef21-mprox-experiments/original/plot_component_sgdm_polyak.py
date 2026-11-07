"""Offline figures for the original-SGDM-convention Polyak replacement.

The legacy plotting functions are reused in a temporary directory. Published
PDF/PNG files are created exclusively; older results and figures are untouched.
This process imports NumPy/Matplotlib through the helpers, but never torch.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile


FILENAMES = {
    "component_pilot_performance": "sgdm_polyak_ablation_performance",
    "component_pilot_mechanisms": "sgdm_polyak_ablation_mechanisms",
    "component_pilot_estimator_detail": "sgdm_polyak_ablation_estimator_detail",
}
VARIANTS = ("full", "polyak", "subgradient", "random_contractive")
MOMENTUM_CONVENTION = "original_sgdm_history_beta"


def validate_provenance(data):
    """Reject the old Polyak convention and missing per-run provenance."""
    if data.get("status") != "complete":
        raise ValueError("All four variants and all five seeds must be complete before plotting.")
    protocol = data.get("protocol", {})
    if protocol.get("momentum_convention") != MOMENTUM_CONVENTION:
        raise ValueError("Expected original SGDM momentum: beta*v_old + (1-beta)*grad_next.")
    if protocol.get("shared_setting", {}).get("beta") != 0.1:
        raise ValueError("The requested original-SGDM momentum coefficient is beta=0.1.")
    if protocol.get("tuning_budget_per_variant") != 0 or protocol.get("tune_budget") != 0:
        raise ValueError("This experiment performs no tuning.")
    seeds = protocol.get("final_seeds")
    if not isinstance(seeds, list) or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Exactly five distinct paired seeds are required.")
    counts = {"new_training": 0, "reused_verified": 0}
    for seed in seeds:
        group = data.get("final_runs", {}).get(str(seed), {})
        if set(group) != set(VARIANTS):
            raise ValueError("Missing or extra variant for seed {}.".format(seed))
        for variant in VARIANTS:
            run = group[variant]
            if run.get("status") != "complete":
                raise ValueError("Incomplete run: seed {}, {}.".format(seed, variant))
            origin = run.get("origin")
            expected = "new_training" if variant == "polyak" else "reused_verified"
            # A functional smoke test may retrain all four branches; formal
            # output must accurately report the 5 new + 15 verified reused runs.
            allowed = (expected, "new_training") if protocol.get("smoke") else (expected,)
            if origin not in allowed:
                raise ValueError("Unexpected provenance for seed {}, {}: {!r}.".format(
                    seed, variant, origin))
            counts[origin] += 1
    if not protocol.get("smoke") and counts != {"new_training": 5, "reused_verified": 15}:
        raise ValueError("Formal output must contain 5 newly trained and 15 verified reused runs.")
    return protocol, counts


def plot_results(path, out_dir=None):
    """Write three measured mean/sample-SD figures, refusing replacements."""
    from plot_component_pilot import plot_results as performance_and_mechanisms
    from plot_component_pilot_mse_detail import plot as estimator_detail

    source = Path(path).resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    validate_provenance(data)
    destination = Path(out_dir).resolve() if out_dir is not None else source.parent
    destination.mkdir(parents=True, exist_ok=True)
    targets = [destination / (stem + "." + extension)
               for stem in FILENAMES.values() for extension in ("pdf", "png")]
    existing = [str(target) for target in targets if target.exists()]
    if existing:
        raise FileExistsError("Refusing to replace existing figures: " + ", ".join(existing))

    with tempfile.TemporaryDirectory(prefix=".sgdm_polyak_plots_", dir=str(destination)) as temporary:
        stage = Path(temporary)
        staged_input = stage / source.name
        shutil.copyfile(str(source), str(staged_input))
        performance_and_mechanisms(staged_input, out_dir=stage)
        with redirect_stdout(io.StringIO()):
            estimator_detail(staged_input)
        for old_stem, new_stem in FILENAMES.items():
            for extension in ("pdf", "png"):
                generated = stage / (old_stem + "." + extension)
                target = destination / (new_stem + "." + extension)
                with generated.open("rb") as read, target.open("xb") as write:
                    shutil.copyfileobj(read, write)
    return [str(target) for target in targets]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Completed sgdm_polyak_results.json.")
    parser.add_argument("--out", type=Path, help="Fresh figure destination; defaults to result directory.")
    args = parser.parse_args(argv)
    try:
        paths = plot_results(args.input, args.out)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)
    return paths


if __name__ == "__main__":
    main()
