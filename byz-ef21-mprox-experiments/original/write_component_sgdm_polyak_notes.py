"""Write provenance and paper text for the original-SGDM Polyak comparison.

This stdlib-only tool creates new documents exclusively. It explicitly
distinguishes the five newly trained Polyak runs from 15 verified reused runs.
"""

import argparse
import json
from pathlib import Path

from plot_component_sgdm_polyak import validate_provenance
from write_component_original_main_notes import _validate as validate_original_setting


SOURCE = Path(__file__).resolve().parent


def _validate(data):
    protocol = validate_original_setting(data)
    _, counts = validate_provenance(data)
    if counts != {"new_training": 5, "reused_verified": 15}:
        raise ValueError("The formal comparison requires 5 new Polyak and 15 verified reused runs.")
    return protocol


def _paper_text():
    return r"""% Original-SGDM momentum convention, beta=0.1. Only the changed
% momentum branch is newly trained; the three unchanged branches are reused
% from the verified fixed-original-main experiment, preserving all old files.
\paragraph{Experimental setting.}
We compare full Byz-EF21-MPROX with three single-component variants on MNIST
linear classification, using a 10,000-example training pool, 1,000 test
examples, $n=20$ clients, and $f=9$ Byzantine clients. All variants use
$\gamma=0.01$, $\beta=0.1$, $\ell_1$ coefficient $\lambda=10^{-4}$,
minibatch size $10$, 1,000 communication rounds, coordinate-wise trimmed mean
(nine entries removed from each tail), and the implemented IPM attack with
strength $0.1$ on uploaded increments. Each client's IID subset contains 500
distinct examples drawn independently from the pool using partition seed 42;
subsets may overlap. The saved allocation is identical for all variants and
paired seeds $42,43,44,45,46$, with matched initialization and minibatch streams.
No hyperparameter search is performed. The common training objective is the
honest-client average cross-entropy plus $\lambda\|x\|_1$, including biases.

The momentum ablation replaces only STORM with the original code's
Byz-EF21-SGDM momentum convention,
\[
v_i^{t+1}=\beta v_i^t+(1-\beta)\nabla f_i(x^{t+1};\xi_i^t),
\qquad \beta=0.1,
\]
so the old estimate has weight $0.1$ and the fresh stochastic gradient has
weight $0.9$. EF21, Top-$k$, robust aggregation, the attack, and the proximal
update are retained. This is a momentum-only ablation, rather than a full
reproduction of the original SGDM baseline. The proximal ablation replaces
only soft-thresholding with the corresponding $\ell_1$ subgradient update,
using $\operatorname{sign}(0)=0$. The compressor ablation uses the unscaled
random coordinate projection $[C_S(u)]_j=u_j\mathbf{1}_{\{j\in S\}}$ instead
of Top-$k$, where $S$ is a uniformly random subset of $k=785$ coordinates in
dimension $d=7850$. It satisfies
$\mathbb E\|C_S(u)-u\|^2=(1-k/d)\|u\|^2$ with contraction parameter
$\alpha=k/d=0.1$ and no $d/k$ rescaling.

The five runs of the revised momentum variant are newly trained. The five
runs for each of the other three unchanged variants are reused after
SHA256 verification from the previous experiment with identical settings,
allocation, initialization, and seed-specific minibatch streams. Comparisons
use communication rounds: Polyak uses one stochastic-gradient evaluation per
client update and STORM uses two. All existing experiment files are preserved.

\paragraph{Figure caption.}
Component ablation under fixed original-main hyperparameters on MNIST linear
classification with CWTM aggregation and IPM attack. Left: the common training
objective, including the identical $\ell_1$ term. Right: test accuracy. Lines
show means over five paired seeds; shading is one sample standard deviation
($\mathrm{ddof}=1$), and round zero is initialization. The Polyak variant uses
the original SGDM convention $v^{t+1}=0.1v^t+0.9\nabla f(x^{t+1};\xi^t)$
while retaining the proximal update. Its five runs are newly trained; the 15
runs of the other three unchanged variants are verified reused results.

\paragraph{Supplementary diagnostics caption.}
Exact-zero parameter fraction, gradient-estimator MSE, compression error,
and EF21 tracking error for the same five paired seeds. Sparsity includes
weights and biases. Every 100 rounds, estimator error is measured relative
to each honest client's full local cross-entropy gradient and averaged over
clients and coordinates; this diagnostic gradient excludes the nonsmooth
regularizer. Compression error is the within-round ratio
$\sum_{i\in\mathcal H}\|c_i-\Delta_i\|^2/
\sum_{i\in\mathcal H}\|\Delta_i\|^2$.
The estimator-detail figure shows the complete measured range and the
within-seed differences from the full method, without smoothing.
"""


def _readme(path, protocol):
    python = r"D:\anaconda3\envs\pytorch\python.exe"
    source = str(SOURCE)
    fresh = str(path.parent.parent / "mnist_linear_cwtm_ipm_new")
    return """# Component ablation with the original SGDM momentum convention

This comparison contains four variants and five paired seeds (42 through 46).
Only the changed Polyak branch is newly trained: **5 new runs and 15 verified
reused runs**, not 20 newly trained runs. The full, subgradient and random
contractive branches are unchanged copies of the previous fixed-original-main
results, checked using SHA256. Each run's `origin` records `new_training` or
`reused_verified`. The original main experiment and all earlier results remain
unchanged in their existing directories. There is no parameter tuning.

## Exact momentum change

```python
# Previous Polyak ablation, beta=0.1 (90% history, 10% fresh gradient)
v_new = (1 - beta) * v_old + beta * grad_next

# Revised ablation: original Byz-EF21-SGDM convention, beta=0.1
v_new = beta * v_old + (1 - beta) * grad_next
# Thus: v_new = 0.1 * v_old + 0.9 * grad_next
```

This replaces only the STORM estimator. EF21, Top-k, CWTM, IPM and the L1
proximal update remain as in the full method. It is not a reproduction of the
whole original SGDM baseline, which uses a different regularization update.

## Unchanged shared settings and pairing

MNIST linear classification; training pool 10,000; test 1,000; clients 20;
Byzantine clients 9; minibatch size 10; rounds 1,000; learning rate 0.01;
beta 0.1; L1 coefficient 0.0001; compression fraction 0.1; CWTM trims nine
values per tail; IPM strength 0.1 on uploaded increments. Dimension d=7,850
includes biases, and k=785. There is no pilot search or validation selection.
These are the same current original-main-code settings as the previous run.

The saved IID allocation independently samples 500 distinct pool examples per
client, with partition seed 42. Different clients may overlap, so complete
coverage is not guaranteed. The allocation is reused exactly; its SHA256 is
`{partition_hash}`. Each revised Polyak seed is paired to the other variants'
same model initialization and minibatch streams. Batch and compressor RNGs are
independent. No historical unsaved partition or hyperparameter is reconstructed.

All four versions report the same objective: the equal-client average
cross-entropy over honest clients plus 0.0001 times the L1 norm of all parameters.
Repeated examples across clients retain their client multiplicities. The
subgradient ablation retains this L1 target, with sign(0)=0; the random
compressor is an unscaled uniform k-coordinate projection with contraction
alpha=k/d=0.1, not unbiased Rand-k.

## Saved outputs

- `sgdm_polyak_results.json`: protocol, all 20 paired run records and origins.
- `logs/`: raw chronological objective/accuracy/sparsity/timing CSVs, per-client
  compression observations and full-local-gradient diagnostics for all runs.
- `*_final_xT.pt`: model at round 1,000, before any history-iterate sampling.
  A separately saved sampled-output checkpoint is not the final model.
- `sgdm_polyak_ablation_performance.pdf`: common training objective and accuracy,
  with five-seed mean curves and sample-SD shading.
- `sgdm_polyak_ablation_mechanisms.pdf`: sparsity and error diagnostics.
- `sgdm_polyak_ablation_estimator_detail.pdf`: full measured MSE range and
  differences paired within seed relative to the full method.
- `sgdm_polyak_experiment_notes.tex`: English setting and captions.

Gradient diagnostics run every 100 rounds, including round zero; estimator MSE
averages over honest clients and coordinates relative to full-local CE gradients
and excludes L1. Compression error pools squared compression error and input
energy within each round; a zero input denominator is undefined, not zero.
All curves are unsmoothed, and shading is +/- one sample SD (ddof=1).

Recorded timings of reused branches remain their original measurements and
are identified by provenance. They are not simultaneous new timing trials.
Update, evaluation and full-gradient-diagnostic time are separate. The horizontal
axis is communication round; Polyak computes one stochastic gradient per update
whereas STORM computes two.

## Reproduction

Use a fresh output directory. The existing fixed-original-main input is read
only; the runner verifies and copies the three unchanged branches, then trains
the five revised Polyak runs:

```powershell
& '{python}' '{source}\\train_component_sgdm_polyak.py' --device cuda --out '{fresh}'
```

The paired reference is the completed fixed-original-main experiment under
`runs_component_original_main/mnist_linear_cwtm_ipm`. See the runner's `--help`
for a nondefault read-only reference or functional smoke-test options. No
hyperparameter search is exposed. Always use a fresh output directory to keep
existing data intact.

Offline figures (no torch import) can be produced in a separate fresh folder:

```powershell
& '{python}' '{source}\\plot_component_sgdm_polyak.py' --input '{input}' --out '{figures_copy}'
```

Generate the English setting, captions and this provenance document separately:

```powershell
& '{python}' '{source}\\write_component_sgdm_polyak_notes.py' --input '{input}' --out '{notes_copy}'
```

Both artifact writers refuse to overwrite existing output files. A completed
result JSON is required. Interpret component effects using the measured paired
results and their uncertainty; the revised momentum is not assumed to perform
better or worse in advance.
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
        "sgdm_polyak_experiment_notes.tex": _paper_text(),
        "README_sgdm_polyak_ablation.md": _readme(path, protocol),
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
