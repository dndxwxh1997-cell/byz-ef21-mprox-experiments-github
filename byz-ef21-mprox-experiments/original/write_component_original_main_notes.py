"""Write provenance, reproduction commands and paper text for completed fixed runs.

This is an offline stdlib-only companion. It creates new files exclusively and
does not change training code, saved metrics, checkpoints or older results.
"""

import argparse
import json
from pathlib import Path


SOURCE = Path(__file__).resolve().parent
EXPECTED_SETTING = dict(gamma=0.01, beta=0.1, prox_lam=0.0001, compress_ratio=0.1)
EXPECTED_TASK = dict(dataset="MNIST", model="linear", aggregator="CWTM",
                     attack_strength=0.1, clients=20, attack_num=9, batch_size=10,
                     training_pool_size=10000, test_size=1000, final_rounds=1000,
                     partition_seed=42, tuning_budget_per_variant=0, tune_budget=0)
VARIANTS = ("full", "polyak", "subgradient", "random_contractive")


def _validate(data):
    if data.get("status") != "complete":
        raise ValueError("Finish all final runs before generating experiment notes.")
    protocol = data["protocol"]
    if protocol.get("smoke"):
        raise ValueError("Smoke-test output cannot be described as the formal experiment.")
    for key, expected in EXPECTED_TASK.items():
        if protocol.get(key) != expected:
            raise ValueError("Unexpected protocol value for {}: {!r}".format(key, protocol.get(key)))
    if protocol.get("final_seeds") != [42, 43, 44, 45, 46]:
        raise ValueError("The formal experiment requires paired seeds 42 through 46.")
    if protocol.get("final_samples_per_client") != [500] * 20:
        raise ValueError("The formal experiment requires 500 samples per client.")
    for key, expected in EXPECTED_SETTING.items():
        if protocol.get("shared_setting", {}).get(key) != expected:
            raise ValueError("Unexpected shared setting for " + key)
        if protocol.get("original_main_config", {}).get(key) != expected:
            raise ValueError("Original-main configuration does not match " + key)
    for seed in protocol["final_seeds"]:
        group = data.get("final_runs", {}).get(str(seed), {})
        if set(group) != set(VARIANTS):
            raise ValueError("Expected exactly four variants for seed {}.".format(seed))
        for variant in VARIANTS:
            run = group[variant]
            if run.get("status") != "complete":
                raise ValueError("Incomplete run: seed {}, {}.".format(seed, variant))
            if any(run.get("setting", {}).get(key) != value for key, value in EXPECTED_SETTING.items()):
                raise ValueError("A final run uses different hyperparameters.")
    return protocol


def _paper_text():
    return r"""% Fixed-original-main ablation. This is a new experiment, not a claim
% that the unsaved historical hyperparameters or client indices were recovered.
\paragraph{Experimental setting.}
We compare the full Byz-EF21-MPROX method with three single-component variants
on MNIST linear classification, using 10,000 training-pool examples and 1,000
test examples, $n=20$ clients, and $f=9$ Byzantine clients. We fix the original
\texttt{train\_comparison.py} configuration: learning rate $\gamma=0.01$,
$\beta=0.1$, $\ell_1$ coefficient $\lambda=10^{-4}$, minibatch size $10$,
1,000 communication rounds, coordinate-wise trimmed mean (nine entries removed
from each tail), and the implemented IPM attack with strength $0.1$ on uploaded
increments. The IID allocation independently draws 500 distinct examples per
client from the training pool with partition seed 42; different clients may
share examples. This fixed allocation is reused for every method and paired
seed $42,43,44,45,46$, with matched initialization and minibatch streams within
each seed. No hyperparameter search is performed. All variants minimize and
report the same honest-client average cross-entropy plus $\lambda\|x\|_1$,
including the bias parameters.

The momentum variant replaces the STORM estimator only with normalized Polyak
momentum $v_i^{t+1}=(1-\beta)v_i^t+\beta\nabla f_i(x^{t+1};\xi_i^t)$.
The proximal variant replaces soft-thresholding only with the corresponding
$\ell_1$ subgradient update, using $\operatorname{sign}(0)=0$.
The compressor variant replaces Top-$k$ only with the unscaled random
coordinate projection $[C_S(u)]_j=u_j\mathbf{1}_{\{j\in S\}}$, where $S$ is
uniform among subsets of size $k=785$ in dimension $d=7850$. Thus all compressed
variants retain the same fraction $k/d=0.1$, and
$\mathbb{E}\|C_S(u)-u\|^2=(1-k/d)\|u\|^2$, with contraction parameter
$\alpha=k/d=0.1$ and no $d/k$ rescaling. EF21, robust aggregation, attack
configuration, and all other algorithmic modules are held fixed in each
single-component comparison. Curves use communication rounds; Polyak requires
one stochastic-gradient evaluation per client update, whereas STORM requires two.

\paragraph{Figure caption.}
Component ablation with the original main-code hyperparameters on MNIST linear
classification under CWTM aggregation and IPM attack. Left: the common training
objective, including the identical $\ell_1$ term. Right: test accuracy. Lines
show the mean over five paired seeds and shading denotes one sample standard
deviation ($\mathrm{ddof}=1$); round zero is initialization. Each ablation
changes only the indicated component, with no hyperparameter tuning.

\paragraph{Supplementary diagnostics caption.}
Exact-zero parameter fraction, gradient-estimator mean squared error,
compression error, and EF21 tracking error for the same runs. Sparsity includes
weights and biases. Every 100 rounds, estimator error is measured against each
honest client's full local cross-entropy gradient and averaged over clients
and coordinates; the gradient excludes the nonsmooth regularizer. Compression
error is the within-round ratio
$\sum_{i\in\mathcal H}\|c_i-\Delta_i\|^2/
 \sum_{i\in\mathcal H}\|\Delta_i\|^2$.
The additional estimator-detail figure shows the complete measured range and
within-seed differences relative to the full method, without smoothing.
"""


def _readme(path, protocol):
    source = str(SOURCE)
    fresh = str(path.parent.parent / "mnist_linear_cwtm_ipm_new")
    python = r"D:\anaconda3\envs\pytorch\python.exe"
    return """# Four component ablations with fixed original-main settings

This directory contains 20 completed runs: four variants and five paired seeds
(42, 43, 44, 45, 46). No tuning, pilot selection, or validation-set selection is
used. Original experiments and earlier ablation results are preserved separately.

## Fixed configuration and provenance

MNIST linear classifier; training pool 10,000; test subset 1,000; 20 clients,
9 Byzantine clients; batch 10; 1,000 rounds; CWTM; IPM strength 0.1; learning rate
0.01; beta 0.1; L1 coefficient 0.0001; compression ratio 0.1. All 7,850 parameters
(including biases) enter the L1 penalty, and k=785 coordinates are retained.

The hyperparameters are taken directly from the current original
`train_comparison.py` function `make_config("Byz-EF21-MPROX", "CWTM", "IPM", 10, 9)`.
The task, sample caps, client counts, minibatch size and training horizon match
the recorded historical `runs/exp7` main experiment. That historical result does
not store gamma, beta, lambda, compression ratio, a source snapshot, or actual
client indices. This is therefore a new experiment using the original current
main-code configuration, not a claim to recover every historical run detail.

The IID allocation follows the existing code's independent sampling rule:
each client receives 500 different indices sampled uniformly without replacement
from the 10,000-example pool; clients may overlap, so complete coverage is not
guaranteed. The partition seed is 42 and saved indices are reused for all runs.
Partition SHA256: `{partition_hash}`.

The full and ablated methods share initialization and minibatch sequences within
each seed. Client batch RNGs and compressor RNGs are independent. The four versions
are full STORM + EF21 + Top-k + proximal update; normalized Polyak instead of
STORM; L1 subgradient instead of proximal update; and an unscaled random k-coordinate
projection instead of Top-k. The random projection has contraction alpha=k/d=0.1
and does not multiply the retained coordinates by d/k.

The common logged objective is the equal-client average cross-entropy over honest
clients plus 0.0001 times the L1 norm of all parameters. Cross-client repeated
examples retain their client multiplicities in this objective. All methods use
the implemented CWTM/IPM behavior, including the normal initialization of all
clients and an IPM attack on uploaded increments.

## Files

- `original_main_results.json`: complete protocol, paired runs, metrics and paths.
- `logs/final/original_main/seed_*/<variant>/attempt_001.csv`: chronological rounds
  0 through 1,000, including common objective, accuracy, sparsity and timings.
- `*_compression_clients.csv`: per-round honest-client compression observations.
- `*_gradient_diagnostics.jsonl`: full-local-CE estimator/tracking diagnostics.
- `*_final_xT.pt`: final chronological model at round 1,000, before any historical
  iterate sampling. The sampled algorithm-output checkpoint is saved separately.
- `original_main_ablation_performance.pdf`: objective/accuracy, five-seed means
  and sample standard deviations.
- `original_main_ablation_mechanisms.pdf`: sparsity and error diagnostics.
- `original_main_ablation_estimator_detail.pdf`: full measured MSE range and
  within-seed differences relative to the full method.
- `original_main_experiment_notes.tex`: English setting and figure captions.

Gradient diagnostics are measured every 100 rounds including initialization.
Estimator MSE excludes L1 and averages squared Euclidean error over honest clients
and all coordinates. Compression error pools squared error and input energy
within a round; zero-input-energy ratios are undefined, not replaced by zero.
Update, evaluation and diagnostic time are recorded separately; elapsed time
includes these costs. Comparisons use the same rounds rather than the same
gradient-evaluation budget (Polyak uses one gradient per update, STORM two).
Curves are unsmoothed and shading is +/- one sample standard deviation (ddof=1).

## Reproduction

Use a fresh output directory. PowerShell (from any directory):

```powershell
& '{python}' '{source}\\train_component_original_main.py' --device cuda --out '{fresh}'
```

The runner fixes all experimental settings and permits no hyperparameter search.
For an independent functional check, use `--smoke` with a different output
directory; its reduced data/client/round counts are not formal results.

The runner automatically starts the offline plotter in a separate process after
all training finishes. To make another figure copy manually, use a fresh folder
(the plotting process imports no torch):

```powershell
& '{python}' '{source}\\plot_component_original_main.py' --input '{input}' --out '{figures_copy}'
```

Generate this documentation and English paper text from completed formal runs:

```powershell
& '{python}' '{source}\\write_component_original_main_notes.py' --input '{input}' --out '{notes_copy}'
```

Figure and documentation writers refuse to replace existing artifacts. To make
another copy, provide a fresh `--out` directory. Training resume behavior is
governed by the immutable protocol and source hashes saved by the new runner.
No conclusion about a component is assumed in advance; use the observed paired
results, including uncertainty, when interpreting the ablation.
    """.format(partition_hash=protocol["final_partition_sha256"], python=python,
           source=source, fresh=fresh, input=str(path),
           figures_copy=str(path.parent / "figures_copy"),
           notes_copy=str(path.parent / "notes_copy"))


def write_notes(path, out_dir=None):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    protocol = _validate(data)
    destination = Path(out_dir).resolve() if out_dir is not None else path.parent
    outputs = {
        "original_main_experiment_notes.tex": _paper_text(),
        "README_original_main_ablation.md": _readme(path, protocol),
    }
    destination.mkdir(parents=True, exist_ok=True)
    existing = [str(destination / name) for name in outputs if (destination / name).exists()]
    if existing:
        raise FileExistsError("Refusing to replace existing notes: " + ", ".join(existing))
    for name, text in outputs.items():
        with (destination / name).open("x", encoding="utf-8", newline="\n") as output:
            output.write(text)
    return [str(destination / name) for name in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = write_notes(args.input, args.out)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, "Notes failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)
    return paths


if __name__ == "__main__":
    main()
