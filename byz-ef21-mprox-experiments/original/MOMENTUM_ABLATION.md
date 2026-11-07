# MPROX momentum ablation

`train_momentum_ablation.py` compares three estimators inside the same
Byz-EF21-MPROX implementation. Write `g_new = grad f_batch(x_next)` and
`g_old = grad f_batch(x)`; STORM uses the same batch for both gradients.

| Variant | Estimator |
| --- | --- |
| STORM (full) | `v_new = g_new + (1-beta) * (v_old-g_old)` |
| Heavy-ball | `v_new = (1-beta) * v_old + beta * g_new` |
| No momentum | `v_new = g_new` |

Heavy-ball is normalized: beta is the fresh-gradient weight. With beta=0.1,
both STORM and heavy-ball retain a history coefficient of 0.9. This avoids
silently switching to the opposite beta convention in `ByzEF21_SGDM.py`.
Every variant retains EF21 tracking, Top-k at 10%, and the L1 proximal step.
No momentum removes the momentum estimator, not EF21's compression memory.

## Run

From the directory containing this file, using an environment with the
repository's dependencies installed:

```powershell
python train_momentum_ablation.py --model linear
python train_momentum_ablation.py --model cnn
```

Each model defaults to MNIST (60,000 training / 10,000 test), 20 clients,
9 Byzantine clients, 1,000 communication rounds, batch size 8, gamma=0.01,
beta=0.1, and L1 lambda=0.001. Three variants x three aggregators
(RFA/CWMed/CWTM) x four attacks (SF/IPM/LF/ALIE) x three seeds (42/43/44)
give 108 runs per model. Use `--aggregators` / `--attacks` to select subsets.
The default data root is `../datasets`; `--data_root` can override it.
Downloading is disabled unless `--download` is supplied.

```powershell
# Small actual-data check; separate output from the formal experiment.
python train_momentum_ablation.py --quick --cpu

# Plot or resume the linear experiment without replacing completed runs.
python train_momentum_ablation.py --model linear --plot_only
python train_momentum_ablation.py --model linear
```

## Reproducibility and output

The allocation uses the existing independent IID sampling rule: each client
uniformly draws N/20 samples without replacement within that client. Samples
may overlap between clients; coverage of the entire training pool is not
guaranteed. The default partition seed is 42, and actual indices are saved.
With the same settings, linear and CNN use the same sample-index allocation.
Within each training seed, variants share initialization and per-client
minibatch order, including when DataLoaders restart. Checkpoint configuration
and partition hashes are checked before completed runs are reused.

LF here flips labels to `9-y` on the first f clients, including initialization.
It does not use the legacy upload-vector approximation to label flipping.
The other attacks and robust aggregators reuse `train_comparison.py`.

Outputs default to `../runs_momentum_ablation/linear` or `cnn`:

- `client_partition.json`: allocation seed and actual client sample indices.
- `momentum_ablation_results.json`: settings, raw per-seed curves, means,
  sample standard deviations, and standard errors of the mean (SEM).
- `momentum_ablation_summary.csv`: final accuracy means, standard deviations,
  SEM, and test losses.
- `momentum_ablation_test_acc.png/.pdf` and `momentum_ablation_test_loss.png/.pdf`:
  mean curves with +/-1 SEM shading.

These are comparisons per communication round, not equal compute budgets:
after initialization, STORM evaluates two gradients per client update;
heavy-ball and no momentum evaluate one. No claim of improved accuracy should
be made until the full experiment has finished.

## Suggested manuscript setup paragraph (no result claims)

```latex
\subsection{Ablation on the Momentum Estimator}
To isolate the effect of the momentum estimator, we compare the full
Byz-EF21-MPROX method with two variants: replacing the STORM estimator
with normalized heavy-ball momentum and removing momentum entirely.
The heavy-ball update is
$v_i^{t+1}=(1-\beta)v_i^t+\beta\nabla f_{\xi_i^{t+1}}(x^{t+1})$,
whereas the no-momentum variant uses
$v_i^{t+1}=\nabla f_{\xi_i^{t+1}}(x^{t+1})$.
All variants retain the same Top-$k$ compression ratio, EF21 tracking,
proximal update, and remaining experimental settings.
For each random seed, the variants share the same initial model,
client datasets, and mini-batch sequence.
We use $\beta=0.1$ for STORM and heavy-ball, corresponding to a
history coefficient of $0.9$, and average results over seeds
$\{42,43,44\}$.
We compare test accuracy over communication rounds, noting that STORM
requires two gradient evaluations per client update, whereas the
other two variants require one.
```

## Tests

```powershell
python -m unittest discover -s tests -p test_momentum_ablation.py -v
```

The tests check formulas, beta=1 equivalence, mode validation, paired batches
across loader restarts, gradient-call counts, and client/server EF21 updates.
