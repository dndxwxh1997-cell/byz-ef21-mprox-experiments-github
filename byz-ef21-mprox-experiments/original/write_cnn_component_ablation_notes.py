"""Write English settings, captions and reproduction notes for the CNN ablation.

Uses the saved completed manifest, never changes training data or prior results,
and refuses to overwrite an existing artifact. No torch import is required.
"""

import argparse
import json
from pathlib import Path


SOURCE = Path(__file__).resolve().parent
ORDER = ("full", "polyak", "subgradient", "no_ef21")


def _validate(data):
    if data.get("status") != "complete":
        raise ValueError("A completed CNN experiment is required")
    protocol = data["protocol"]
    if (protocol.get("experiment") != "nonconvex_cnn_component_ablation_v1"
            or protocol.get("model") != "cnn"):
        raise ValueError("Unexpected experiment protocol")
    if protocol.get("final_seeds") != [42, 43, 44, 45, 46]:
        raise ValueError("Five paired seeds 42 through 46 are required")
    if set(data.get("variants", {})) != set(ORDER):
        raise ValueError("Expected full, Polyak, L1 subgradient and no-EF21 variants")
    for seed in protocol["final_seeds"]:
        runs = data.get("final_runs", {}).get(str(seed), {})
        if set(runs) != set(ORDER):
            raise ValueError("Missing variants for seed " + str(seed))
        for variant in ORDER:
            if (runs[variant].get("status") != "complete"
                    or runs[variant].get("origin") != "new_training"):
                raise ValueError("All 20 CNN runs must be complete and newly trained")
    if not protocol.get("smoke", False):
        expected = dict(clients=20, attack_num=9, batch_size=10,
                        training_pool_size=10000, test_size=1000, final_rounds=1000)
        for key, value in expected.items():
            if protocol.get(key) != value:
                raise ValueError("Unexpected shared setting: " + key)
        setting = protocol["shared_setting"]
        for key, value in dict(gamma=0.01, beta=0.1, prox_lam=1e-4,
                               compress_ratio=0.1).items():
            if setting.get(key) != value:
                raise ValueError("Unexpected fixed hyperparameter: " + key)
    return protocol


def _paper_text(protocol):
    smoke = "% FUNCTIONAL SMOKE CHECK ONLY; do not report as a formal experiment.\n" if protocol.get("smoke") else ""
    return smoke + r"""\paragraph{Experimental setting.}
We study a nonconvex $\ell_1$-regularized MNIST CNN classification task,
using a 10,000-example training pool, 1,000 test examples, $n=20$ clients,
and $f=9$ Byzantine clients. The original CNN receives grayscale images
resized to $32\times32$ and has $d=268{,}362$ trainable parameters, including
biases. All four variants use minibatch size $10$, $1{,}000$ communication
rounds, $\gamma=0.01$, $\beta=0.1$, $\lambda=10^{-4}$, Top-$k$ compression
with $k=26{,}836$ (no rescaling), coordinate-wise trimmed mean aggregation
(nine entries removed from each tail), and the implemented IPM attack with
strength $0.1$. Thus $\alpha=k/d\approx0.0999993$. No hyperparameters are tuned.
The saved allocation independently samples 500 distinct training-pool
examples per client with partition seed 42; different clients may overlap,
so allocation of every pool example is not guaranteed. This allocation is
shared by all methods and five paired seeds $42,43,44,45,46$, with identical
model initialization and seed-specific minibatch streams. All 20 runs are
newly trained. The common objective is the equal-client average
cross-entropy over honest clients plus $\lambda\|x\|_1$, including biases.

The full method uses STORM, EF21, Top-$k$, robust aggregation and a proximal
update. The momentum ablation substitutes the original SGDM convention
$v_i^{t+1}=0.1v_i^t+0.9\nabla f_i(x^{t+1};\xi_i^t)$ for STORM and retains
the other components. The proximal ablation replaces only soft-thresholding
with $x^{t+1}=x^t-\gamma[\widehat g^t+\lambda\operatorname{sign}(x^t)]$,
where $\operatorname{sign}(0)=0$, preserving the same regularized objective.
The EF21 ablation retains STORM, Top-$k$ and the proximal update, but directly
uploads $c_i^{t+1}=\operatorname{Top}_k(v_i^{t+1})$ for robust aggregation:
there is no difference compression and no accumulated message recovery.
Its initial message is likewise $\operatorname{Top}_k(v_i^0)$ rather than
the full initial estimate. The IPM transformation is applied to the uploaded
vectors: increments with EF21 and compressed estimates without EF21.

\paragraph{Figure caption.}
Component ablation for nonconvex $\ell_1$-regularized MNIST CNN classification
with fixed shared hyperparameters, CWTM aggregation and IPM attack. Left:
the common training objective, including the identical $\ell_1$ term. Right:
test accuracy. Curves show means over five paired seeds and shading denotes
one sample standard deviation ($\mathrm{ddof}=1$); round zero is
initialization. Objective and accuracy are evaluated every ten communication
rounds without smoothing. All four branches are newly trained.

\paragraph{Supplementary diagnostics caption.}
Exact-zero parameter fraction, gradient-estimator MSE, relative compression
error and message-estimator discrepancy for the same paired runs. Sparsity
includes weights and biases. Every 100 rounds, estimator MSE is measured
relative to each honest client's full local cross-entropy gradient and
averaged over clients and coordinates; this diagnostic gradient excludes
the nonsmooth regularizer. Compression error is
$\sum_{i\in\mathcal H}\|C(u_i)-u_i\|^2/
\sum_{i\in\mathcal H}\|u_i\|^2$, where the input is the estimate difference
$u_i=v_i-g_i$ for EF21 and the full estimate $u_i=v_i$ for its ablation.
The same mathematical ratio therefore measures different compression inputs
across these variants. The message residual is
$|\mathcal H|^{-1}\sum_{i\in\mathcal H}\|m_i-v_i\|^2/d$, where $m_i$ is the
reconstructed honest message with EF21 and the directly compressed honest
message without EF21; the latter is not an EF21 tracking state. Update,
evaluation and full-gradient diagnostic times are recorded separately.
Comparisons are by communication round: STORM uses two stochastic-gradient
evaluations per client update, whereas Polyak uses one.
"""


def _readme(path, protocol):
    python = r"D:\anaconda3\envs\pytorch\python.exe"
    fresh = path.parent.parent / "mnist_cnn_cwtm_ipm_new"
    text = """# Nonconvex L1-regularized CNN component ablation

All four CNN variants are newly trained using five paired seeds (42--46).
There is no parameter tuning or reuse of linear-model results. The original
main experiment and all earlier result files remain unchanged; hashes are
saved in the experiment manifest and checked after training.

## Fixed shared setting

MNIST CNN, 10,000 training-pool examples and 1,000 test examples; 20 clients,
9 Byzantine; batch size 10; 1,000 rounds; gamma=0.01; beta=0.1;
L1 coefficient=0.0001; Top-k fraction=0.1; CWTM trims 9 entries per tail;
IPM attack strength=0.1. The existing grayscale CNN receives images resized
to 32 by 32. It has d=268,362 parameters including biases, giving k=26,836
and contraction alpha=k/d=0.09999925473800314. Top-k is not rescaled.

These are the original-main hyperparameters and saved CNN main-experiment
task sizes. Historical runs do not contain a source snapshot or saved client
indices: this experiment follows the original IID allocation rule with newly
saved partition seed 42; it does not claim to recover an unsaved old split.

The saved partition independently selects 500 distinct pool examples for each
client; subsets may overlap and the pool need not be fully covered.
Partition SHA256: `{partition}`.
Every method and seed uses the same indices. Within each seed, the initial
model, initial stochastic-gradient estimates and minibatch streams are paired.
The no-EF21 variant starts with a compressed initial server message because
its compression/reconstruction module is different.

## Four variants

```python
# Full: STORM with EF21 difference compression and accumulated recovery
v_next = grad_next + (1 - beta) * (v_old - grad_old)
c = topk(v_next - g_old)
g_next = g_old + c
g_aggregate = robust_aggregate(g_next_list)
x_next = soft_threshold(x - gamma * g_aggregate, gamma * lam)

# Momentum ablation: only replace STORM by original SGDM's convention
v_next = beta * v_old + (1 - beta) * grad_next
# beta=0.1: 10% history + 90% fresh gradient; EF21 and prox retained

# Proximal ablation: keep L1, replace only the server update
x_next = x - gamma * (g_aggregate + lam * sign(x))
# sign(0)=0

# EF21 ablation: no difference compression or cumulative message recovery
c = topk(v_next)
g_aggregate = robust_aggregate(c_list)
x_next = soft_threshold(x - gamma * g_aggregate, gamma * lam)
```

The snippets illustrate the module definitions; the runner retains the existing
dispatch/client-update/upload/aggregate order. The initial no-EF21 message
is also Top-k(v0). The IPM transformation is identical on uploaded vectors,
but these are EF21 increments for three branches and compressed STORM estimates
for no-EF21. The attack is therefore not applied to an invented accumulated
state in the no-EF21 branch.

All reported objectives are the honest-client mean CE plus lambda times
the L1 norm of all parameters, including biases. Overlapping examples retain
their client multiplicities. Evaluation is every ten rounds, while compression
and update timings are logged every round. True full-local CE-gradient
diagnostics run every 100 rounds including zero; the nonsmooth L1 term is
excluded from gradient-estimator MSE. Its cost is recorded separately.

Relative compression error pools error energy and compressor-input energy over
honest clients. The compressor input is v-g with EF21 and v without EF21,
so these ratios are not errors for an identical input vector. Message residual
uses ||m-v||^2/d for the reconstructed honest message m (EF21) or directly
compressed honest message m (no-EF21). No-EF21 has no EF21 tracking state.
All figures use unsmoothed five-seed means and +/- one sample SD (ddof=1).

## Saved outputs

- `cnn_component_results.json`: immutable protocol and 20 paired run records.
- `logs/`: raw objective/accuracy/sparsity/timing metrics, per-round update and
  per-client compression observations, and full-local-gradient diagnostics.
- `*_final_xT.pt`: final model at round 1,000, before history-iterate sampling.
  A separately saved sampled output is not the final model.
- `cnn_component_ablation_performance.pdf`: four objective and accuracy curves.
- `cnn_component_ablation_mechanisms.pdf`: sparsity and error diagnostics.
- `cnn_component_experiment_notes.tex`: English setting and figure captions.

Timings are hardware-dependent and separate update, evaluation and diagnostic
costs. The comparison axis is communication rounds; STORM uses two stochastic
gradient evaluations per client update and Polyak uses one.

## Reproduction

Run in a fresh output directory to preserve every prior experiment:

```powershell
& '{python}' '{source}\\train_cnn_component_ablation.py' --device cuda --out '{fresh}'
```

To reproduce figures in another fresh folder, use a separate plotting process
(the plotter imports NumPy and Matplotlib, never torch):

```powershell
& '{python}' '{source}\\plot_cnn_component_ablation.py' --input '{input}' --out '{figures}'
```

Generate the English text and this README into another fresh folder:

```powershell
& '{python}' '{source}\\write_cnn_component_ablation_notes.py' --input '{input}' --out '{notes}'
```

Artifact writers require all 20 newly trained runs and refuse to replace
existing files. Interpret component effects from the paired measured results
and their uncertainty; no ranking is assumed in advance.
""".format(partition=protocol.get("final_partition_sha256", "not recorded"),
           python=python, source=str(SOURCE), fresh=str(fresh), input=str(path),
           figures=str(path.parent / "figures_copy"), notes=str(path.parent / "notes_copy"))
    if protocol.get("smoke"):
        text = "**FUNCTIONAL SMOKE CHECK: not a formal experiment.**\n\n" + text
    return text


def write_notes(path, out_dir=None):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    protocol = _validate(data)
    destination = Path(out_dir).resolve() if out_dir else path.parent
    outputs = {
        "cnn_component_experiment_notes.tex": _paper_text(protocol),
        "README_cnn_component_ablation.md": _readme(path, protocol),
    }
    existing = [str(destination / name) for name in outputs if (destination / name).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite notes: " + ", ".join(existing))
    destination.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        with (destination / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    return [str(destination / name) for name in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = write_notes(args.input, args.out)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, "Notes failed: {}\n".format(error))
    for name in paths:
        print("Saved: " + name)
    return paths


if __name__ == "__main__":
    main()
