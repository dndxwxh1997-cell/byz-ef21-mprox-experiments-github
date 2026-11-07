"""Plot the fixed-original-main ablation without importing a training runtime.

Reuse the existing validated plotters in a temporary directory. Published
filenames describe this experiment, and existing artifacts are never replaced.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile


FILENAMES = {
    "component_pilot_performance": "original_main_ablation_performance",
    "component_pilot_mechanisms": "original_main_ablation_mechanisms",
    "component_pilot_estimator_detail": "original_main_ablation_estimator_detail",
}


def plot_results(path, out_dir=None):
    """Write three measured mean/sample-SD figures (PDF and PNG), exclusively."""
    from plot_component_pilot import plot_results as performance_and_mechanisms
    from plot_component_pilot_mse_detail import plot as estimator_detail

    source = Path(path).resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError("All 20 fixed-parameter final runs must be complete before plotting.")
    protocol = data.get("protocol", {})
    if protocol.get("tuning_budget_per_variant") != 0 or protocol.get("tune_budget") != 0:
        raise ValueError("This plotter requires the zero-tuning original-main protocol.")
    destination = Path(out_dir).resolve() if out_dir is not None else source.parent
    destination.mkdir(parents=True, exist_ok=True)
    targets = [destination / (stem + "." + extension)
               for stem in FILENAMES.values() for extension in ("pdf", "png")]
    existing = [str(target) for target in targets if target.exists()]
    if existing:
        raise FileExistsError("Refusing to replace existing figures: " + ", ".join(existing))

    # The supplemental plotter writes beside its input. A temporary copy keeps
    # every legacy 'pilot' filename out of the experiment's published directory.
    with tempfile.TemporaryDirectory(prefix=".original_main_plots_", dir=str(destination)) as temporary:
        stage = Path(temporary)
        staged_input = stage / source.name
        shutil.copyfile(str(source), str(staged_input))
        performance_and_mechanisms(staged_input, out_dir=stage)
        # The reused helper reports its temporary paths; report only published
        # artifact paths to callers of this wrapper.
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
                        help="Completed original_main_results.json.")
    parser.add_argument("--out", type=Path, help="Fresh figure destination; defaults to result directory.")
    args = parser.parse_args(argv)
    try:
        paths = plot_results(args.input, args.out)
    except (OSError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)
    return paths


if __name__ == "__main__":
    main()
