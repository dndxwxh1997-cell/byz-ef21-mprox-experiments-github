"""Write reproducibility notes and concise English text for the completed grid.

This stdlib-only reader never imports training code or modifies old results.
Only complete formal eight-group grids are accepted; output files are exclusive.
"""

import argparse
import hashlib
import json
from pathlib import Path


ORDER = ("full", "polyak", "subgradient", "no_ef21")
SEEDS = (42, 43, 44, 45, 46)
AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF", "ALIE")
SOURCE = Path(__file__).resolve().parent
OUTPUTS = ("README_cnn_ablation_grid.md", "cnn_ablation_grid_experiment_notes.tex")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(path):
    path = Path(path).resolve()
    grid = read_json(path)
    require(grid.get("schema") == "cnn_ablation_grid_v1" and grid.get("status") == "complete",
            "A completed eight-group CNN ablation grid is required")
    require(grid.get("new_training_run_count") == 140 and grid.get("verified_reused_run_count") == 20
            and grid.get("total_run_count") == 160, "Expected exactly 140 new and 20 verified reused runs")
    p = grid["protocol"]
    require(p.get("smoke") is False and p.get("model") == "cnn" and p.get("model_dimension") == 268362,
            "Only formal nonconvex CNN results may receive paper text")
    required = dict(clients=20, attack_num=9, batch_size=10, training_pool_size=10000,
                    test_size=1000, final_rounds=1000, partition_seed=42,
                    evaluate_every=10, diagnostic_every=100)
    for field, value in required.items():
        require(p.get(field) == value, "Unexpected original shared setting: " + field)
    for field, value in dict(gamma=.01, beta=.1, prox_lam=.0001, compress_ratio=.1).items():
        require(p.get("shared_setting", {}).get(field) == value, "Unexpected shared parameter: " + field)
    require(p.get("final_seeds") == list(SEEDS) and p.get("evaluation_rounds") == list(range(0, 1001, 10))
            and p.get("final_diagnostic_rounds") == list(range(0, 1001, 100)), "Paired seed/schedule differs")
    require(p.get("tune_budget") == p.get("tuning_budget_per_variant") == 0,
            "The original experiment must have zero tuning")
    require(p.get("L1_includes_bias") is True, "L1 must include biases")
    entries = grid.get("groups", [])
    pairs = {(a, b) for a in AGGREGATORS for b in ATTACKS}
    require(len(entries) == 8 and {(e.get("aggregator"), e.get("attack")) for e in entries} == pairs,
            "The eight requested aggregation/attack combinations are required")
    reused = []
    for entry in entries:
        file = Path(entry["result_file"])
        file = file.resolve() if file.is_absolute() else (path.parent / file).resolve()
        require(entry.get("status") == "complete" and entry.get("result_sha256") == sha256(file),
                "Group is incomplete or its saved SHA differs: " + entry["id"])
        result = read_json(file)
        gp = result["protocol"]
        require(result.get("status") == "complete" and gp.get("aggregator") == entry["aggregator"]
                and gp.get("attack") == "compressed_message_" + entry["attack"], "Group identity differs")
        for field in tuple(required) + ("shared_setting", "final_seeds", "evaluation_rounds",
                                        "final_diagnostic_rounds", "final_partition_sha256"):
            require(gp.get(field) == p.get(field), "Group changed shared setting: " + field)
        require(set(result.get("variants", {})) == set(ORDER), "Unexpected variants")
        for seed in SEEDS:
            runs = result.get("final_runs", {}).get(str(seed), {})
            require(set(runs) == set(ORDER), "A paired run is missing")
            for run in runs.values():
                require(run.get("status") == "complete" and len(run.get("metrics", [])) == 101,
                        "Each run must contain all 101 evaluated rounds")
                require([row.get("round") for row in run["metrics"]] == list(range(0, 1001, 10)),
                        "Metric observation schedule differs")
        if entry.get("origin") == "reused_verified":
            reused.append(entry["id"])
        else:
            require(entry.get("origin") == "new_training", "Unexpected result origin")
    require(reused == ["cwtm_ipm"], "Only the verified original CWTM/IPM group may be reused")
    return path, grid


def paper_text():
    return r"""\paragraph{Experimental setting.}
We conduct component ablations on the nonconvex $\ell_1$-regularized MNIST
CNN task using both RFA and CWTM aggregation and four implemented Byzantine
attacks (SF, IPM, LF, and ALIE), yielding eight combinations. Each combination
compares full Byz-EF21-MPROX, original-SGDM Polyak momentum
($v^{t+1}=0.1v^t+0.9\nabla f(x^{t+1};\xi^t)$), an $\ell_1$-subgradient update
in place of the proximal update, and direct $\operatorname{Top}_k(v^{t+1})$
uploads in place of EF21 difference compression and accumulated recovery.
The latter retains STORM, Top-$k$, robust aggregation, and the proximal update.
All methods optimize the same honest-client-average cross-entropy plus
$10^{-4}\|x\|_1$, including biases. We fix $n=20$, $f=9$, batch size $10$,
$1{,}000$ rounds, $\gamma=0.01$, $\beta=0.1$, and an unscaled Top-$k$
compressor with $k=26{,}836$ out of $d=268{,}362$ parameters
($\alpha=k/d\approx0.0999993$). No hyperparameters are tuned. The training
pool contains $10{,}000$ examples and the test set contains $1{,}000$ examples;
images are resized to $32\times32$. A fixed allocation independently samples
$500$ distinct examples per client using partition seed $42$; client subsets
may overlap. This allocation and the seed-specific initializations/minibatch
streams are shared across methods and combinations. Results use five paired
seeds $42$--$46$: $140$ runs are new and the $20$ previously verified CWTM/IPM
runs are reused without retraining.

RFA uses equal input weights, arithmetic-mean initialization, and inverse
distance weights $1/\max\{\|z_i-y\|_2,10^{-10}\}$ for at most $100$
Weiszfeld iterations. It stops when the absolute iterate displacement is
less than $10^{-7}$ and, matching the original implementation, returns the
previous iterate on that stopping branch; no approximation certificate is
available. CWTM removes nine values from each coordinate's lower and upper
tails. The original uploaded-message attack definitions are preserved:
SF negates each Byzantine client's own upload; IPM sends $-0.1\mu$;
LF sends $-\mu$ as the original message proxy, without changing training
labels; ALIE sends $\mu+1.335388348483105\sigma$, where $\mu$ and $\sigma$
are the honest-upload coordinate-wise mean and sample standard deviation.
Attacks act on EF21 increments, or on directly compressed STORM estimates
in the EF21 ablation. New runs use three independent worker processes and
lossless CPU storage of iterate histories; these choices change runtime
only. Their wall times should not be compared directly with the earlier
serial CWTM/IPM run times.

\paragraph{Figure caption.}
Component ablations for nonconvex $\ell_1$-regularized MNIST CNN
classification under RFA/CWTM and SF/IPM/LF/ALIE. Each combination compares
full Byz-EF21-MPROX with the Polyak, proximal, and EF21 ablations at identical
fixed hyperparameters. The two panels show the common regularized training
objective and test accuracy versus communication round. Curves are means
over five paired seeds, with one sample standard deviation
($\mathrm{ddof}=1$) as shading. Round zero denotes initialization; objective
and accuracy are observed every ten rounds, without smoothing or
interpolation. LF denotes the original message proxy rather than actual
label corruption. The CWTM/IPM observations are reused from the verified
previous experiment.

\paragraph{Diagnostics and retained plotting data.}
The raw exports retain all $8\times4\times5\times101=16{,}160$ evaluated
metric rows, the original integer communication rounds, and accuracies as
fractions in $[0,1]$. Full-gradient diagnostic observations are saved every
$100$ rounds. Relative compression error uses input $v_i-g_i$ with EF21
and $v_i$ without EF21, so the two ratios concern different inputs.
Estimator errors are measured along each method's own trajectory and
cannot alone establish algorithmic superiority. The saved CSV/NPZ arrays
and editable style JSON support offline recolouring and relabelling without
training again.
"""


def readme(path, grid):
    p = grid["protocol"]
    alpha = 26836 / 268362
    text = """# Eight-group nonconvex CNN component ablation

This is the fixed original-parameter extension to RFA/CWTM crossed with
SF/IPM/LF/ALIE. Each group has four variants and five paired seeds (42--46).
There are 160 runs in total: 140 new runs and 20 read-only, verified reused
CWTM/IPM runs. Old main experiments, source modules, models and result files
are preserved. No parameter tuning is performed. The input grid manifest
and each group manifest retain provenance and source/data/artifact hashes.

## Fixed common task and parameters

| Item | Value |
|---|---|
| Task | Nonconvex L1-regularized CNN classification on MNIST |
| Architecture | Original two-convolution/two-linear-layer CNN, 268,362 parameters |
| Images | Original PIL Resize to 32x32, then ToTensor; no augmentation |
| Data | First 10,000 training-pool samples; first 1,000 test samples |
| Clients / Byzantine | 20 / 9 |
| Training minibatch | 10 |
| Communication rounds | 1,000 |
| Learning rate gamma | 0.01 |
| STORM beta / original SGDM beta | 0.1 / 0.1 |
| L1 coefficient | 0.0001, including all weights and biases |
| Top-k | k=26,836; nominal ratio=0.1; no rescaling |
| Contractive parameter | alpha=k/d={alpha:.17g} |
| Tuning budget | Zero for every variant and combination |
| Seeds | 42, 43, 44, 45, 46, paired across all runs |
| Partition seed | 42; each client independently samples 500 distinct indices |

The allocation is uniform IID sampling within each client. Clients can share
samples; it is not a disjoint exhaustive partition and does not guarantee
allocation of every training-pool example. The saved allocation is used
byte-for-byte across all groups and seeds. Initialization and each client's
minibatch stream are paired by training seed. The same objective is recorded
for all variants: the equal-client mean empirical cross-entropy over the 11
honest clients plus lambda times the L1 norm of every parameter, including
biases. Shared examples retain their correct multiplicity in that objective.
The pool/test sizes above are the actual code configuration; no claim is made
that these runs trained on the full 60,000/10,000 MNIST sets.

## Four variants

1. **Full MPROX** uses STORM, EF21, Top-k, robust aggregation and soft thresholding.
2. **Polyak** replaces STORM only with the original SGDM convention:
   `v_next = 0.1 * v_old + 0.9 * grad_next`. EF21/Top-k/prox remain.
3. **L1 subgradient** keeps STORM/EF21/Top-k/aggregation and the identical L1
   objective, replacing soft thresholding only with
   `x_next = x - gamma * (aggregate + lambda * sign(x))`, where `sign(0)=0`.
4. **No EF21** retains STORM/Top-k/prox and directly uploads `TopK(v_next)`.
   There is no difference compression and no accumulation of updates; the
   server replaces each received message. Its initial message is likewise
   `TopK(v0)`, while the initial model, stochastic estimate and minibatch
   streams remain paired. This initial-message change is part of removing
   EF21's compression/reconstruction module.

## Aggregators and actual original attack definitions

RFA uses uniform input weights and starts at the arithmetic mean of received
server estimates. Its Weiszfeld weight is `1/max(norm(z_i-y), nu)`, with
`nu=1e-10`, maximum 100 inner iterations and absolute stopping test
`norm(y_new-y) < 1e-7`. On that stopping branch the original code returns the
previous `y`; this extension preserves that behavior. It does not record or
claim an approximation certificate. CWTM removes 9 values from both tails
of each coordinate, averaging the remaining 2 of 20 values.

All attacks alter uploaded messages from the first 9 clients. Let mu and sigma
be the honest-upload coordinate-wise mean and sample SD (`unbiased=True`).

| Attack | Actual implementation preserved from the original code |
|---|---|
| SF | Negate each Byzantine client's own uploaded vector |
| IPM | Send `-0.1 * mu` |
| LF | Send `-mu`; original message proxy, **training labels are not changed** |
| ALIE | Send `mu + 1.335388348483105 * sigma` |

The ALIE coefficient is the original inverse-normal approximation at 10/11.
The attack transforms increments in EF21 variants and directly compressed
estimates without EF21. The rule/strength is held fixed within each group,
while the message representation necessarily changes when EF21 is removed.
All clients are honestly initialized, preserving the original initialization
policy. No attacks or algorithms were silently replaced to improve curves.

## Saved observations and offline figure editing

Objective, test accuracy and sparsity are evaluated at communication rounds
`0,10,20,...,1000`. Thus every seed/variant has 101 actual observations and
`metrics_long.csv` has exactly **16,160 raw rows**. Round zero is initialization.
Accuracy in CSV/NPZ is a fraction in [0,1]; figure axes show percent. Missing
optional quantities (such as round-zero compression error) are blank/NaN.
No measured values are rounded for display in the export, smoothed or
interpolated. CSV numbers use 17 significant digits for float64 round-trip.

The plotter writes these files to `figures_and_exports/` by default:

- `metrics_long.csv`: group, aggregator, attack, seed, variant,
  communication_round, test_accuracy, train_objective, train_ce, l1_penalty,
  exact_zero_fraction, elapsed_seconds and all other scalar saved metrics.
  Both long CSVs also retain `attack_implementation` and
  `labels_are_modified=false`; LF is explicitly `original_message_proxy`,
  so a separately copied CSV cannot silently imply actual label flipping.
- `metrics_mean_sd.csv`: per-group/variant/round mean, sample SD (ddof=1)
  and nonmissing sample count for every metric. These are standard deviations,
  not standard errors, and not confidence intervals.
- `diagnostics_long.csv` and `diagnostics_mean_sd.csv`: full-gradient probes
  at rounds 0,100,...,1000, totaling 1,760 raw diagnostic observations.
- `curve_arrays.npz`: raw arrays with axes group, variant, seed, round;
  metric arrays use `communication_round`, diagnostic arrays `diagnostic_round`.
  It loads with `numpy.load(path, allow_pickle=False)` and contains no pickle.
- Eight per-group two-panel PDF/PNG files: objective and test accuracy.
- `cnn_ablation_grid_accuracy.pdf/png` and `cnn_ablation_grid_objective.pdf/png`:
  two 2x4 overviews, with aggregator rows and attack columns.
  LF panels are explicitly titled **LF (message proxy)** so a PDF/PNG shared
  on its own cannot imply actual training-label corruption.
- `plot_style.json`, `export_provenance.json` and `REDRAW_INSTRUCTIONS.txt`.
  Provenance retains the complete per-group `aggregation_implementation` and
  `attack_definition`, including the LF proxy formula and unchanged labels.

Every per-seed group manifest additionally retains metric dictionaries,
individual CSV/JSONL logs, per-round update/compression observations, timing,
final xT and the separately sampled-iterate model. All 1,000 training rounds
are preserved in the round logs even though full accuracy evaluation is every
10 rounds. Unmeasured intermediate accuracies are never invented.

To recolour a figure, copy `plot_style.json`, edit each variant's `color`,
`linestyle`, `linewidth`, or optional `label` and `shade_alpha`, then redraw
into a **fresh output directory**. This reads saved metrics and does not
import torch or retrain anything:

```powershell
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B plot_cnn_ablation_grid.py `
  --input '{manifest}' `
  --style 'edited_style.json' --out '{redraw}'

# Equivalent individual overrides (use a fresh --out for each redraw):
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B plot_cnn_ablation_grid.py `
  --input '{manifest}' --out '{redraw2}' `
  --color 'full=#0072B2' --linestyle 'polyak=--' --label 'polyak=Polyak momentum'
```

## Diagnostics and runtime interpretation

Exact-zero sparsity includes all parameters, including biases. Full-gradient
diagnostics compare the stochastic estimator against each honest client's
full local cross-entropy gradient; the target excludes the nonsmooth L1 term.
Relative compression error is `sum ||C(u_i)-u_i||^2 / sum ||u_i||^2` over honest
clients: `u_i=v_i-g_i` for EF21 and `u_i=v_i` without EF21. These are different
inputs. A smaller ratio therefore does not establish a uniformly better
algorithm. Gradient errors are measured on each method's own evolving
trajectory, and their magnitudes alone cannot establish superiority. The
generic message-residual metric also is not an EF21 memory state for the
no-EF21 variant. Both raw trajectories and their definitions are retained.

New groups use {jobs} independent worker processes sharing the GPU, with
8 CPU threads per process and exact detached CPU copies of iterate histories.
Only history storage and scheduling are changed; training tensors and update
formulas are unchanged. The runtime adapter has independent equivalence
tests; a fixed-parameter 1-vs-3 hardware probe also produced identical final
parameter hashes. The old CWTM/IPM group ran serially with GPU history storage,
so its wall times cannot be directly compared with new concurrent wall times.
Use communication rounds for the curves. STORM takes two stochastic-gradient
evaluations per client update; original SGDM Polyak takes one.

## Reproduction and verification commands

Run from the source directory `{source}`. The original experiment and reused
CWTM/IPM result must remain available so their immutable provenance can be
checked. This command creates a new formal output (or safely resumes its own
manifest); it never overwrites an earlier group or run attempt:

```powershell
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -u -B train_cnn_ablation_grid.py `
  --device cuda --jobs 3 --out '{new_formal}' --no-postprocess
```

After all groups finish, verify each of the seven new group manifests with
`verify_cnn_ablation_grid.py --group GROUP/cnn_component_results.json`, then:

```powershell
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B verify_cnn_ablation_grid.py --input '{manifest}'
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B replay_cnn_ablation_grid.py --input '{manifest}' --device cuda
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B plot_cnn_ablation_grid.py --input '{manifest}'
& 'D:\\anaconda3\\envs\\pytorch\\python.exe' -B write_cnn_ablation_grid_notes.py --input '{manifest}'
```

The replay independently reloads all final models, recomputes the final common
objective and test metrics, and certifies checkpoint hashes without training.
Verification/plot/notes outputs are exclusive; choose a fresh `--out` if a
report or figure already exists. The read-only CWTM/IPM reference certificates
are validated and reused. Formal grid manifest SHA256: `{manifest_sha}`.
Partition digest: `{partition_sha}`.
"""
    return text.format(alpha=alpha, manifest=path, source=SOURCE,
                       redraw=path.parent / "redraw_custom_v2", redraw2=path.parent / "redraw_custom_v3",
                       new_formal=path.parent.parent / "formal_new", jobs=p["jobs"],
                       manifest_sha=sha256(path), partition_sha=p["final_partition_sha256"])


def write_notes(input_path, out_dir=None):
    path, grid = validate(input_path)
    out = Path(out_dir).resolve() if out_dir else path.parent
    if any((out / name).exists() for name in OUTPUTS):
        raise FileExistsError("Notes already exist; choose a fresh --out directory")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in zip(OUTPUTS, (readme(path, grid), paper_text())):
        with (out / name).open("x", encoding="utf-8") as stream:
            stream.write(text)
    return [out / name for name in OUTPUTS]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = write_notes(args.input, args.out)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, "Notes failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + str(path))
    return paths


if __name__ == "__main__":
    main()
