# Four-component ablation

This standalone experiment compares four variants on MNIST using a linear classifier, coordinate-wise trimmed mean (CWTM), and the IPM attack. It measures the effects of the gradient estimator, L1 update, and compressor while holding the other components fixed. The original experiment scripts and algorithm files are not changed.

## Shared setup

The default experiment uses a 60,000-example training pool and the full 10,000-example test set, 20 clients including 9 Byzantine clients, 1,000 communication rounds, batch size 8, learning rate 0.01, momentum parameter 0.1, L1 coefficient 0.001, compression ratio 0.1, and IPM strength 0.1. The four variants and five training seeds, 42–46, give 20 training runs.

The IID allocation is constructed once with partition seed 42: each client independently samples 3,000 examples uniformly without replacement from the training pool. Client datasets may overlap. This same allocation is fixed across all five training seeds and all variants; within each training seed, variants also share initial parameters and minibatch sequences. L1 regularization covers all trainable parameters, including the linear layer's bias.

The execution environment is Windows, Python 3.8.20, PyTorch 2.0.1+cu117, and an NVIDIA T600 GPU.

The inherited IPM attack replaces each Byzantine uploaded EF21 increment by `-0.1 * mean(honest uploaded increments)` before the server accumulates its per-client gradient state. The attack acts on increments, not directly on the accumulated gradient estimates.

| Variant | Single changed component relative to full MPROX |
|---|---|
| Full MPROX | STORM estimator, L1 proximal step, and Top-k compression |
| Polyak momentum | Replace STORM with the normalized heavy-ball update, `v_next = (1-beta)*v_old + beta*grad_next` |
| L1 subgradient | Replace the proximal step with an explicit L1 subgradient step, using `sign(0) = 0` |
| Contractive random-k | Replace Top-k with an unscaled uniformly sampled k-coordinate compressor |

For the random compressor, `C(v)` retains the selected coordinates unchanged and sets all others to zero. With `k` coordinates chosen uniformly without replacement from dimension `d`,

```text
E[||C(v) - v||^2] = (1 - k/d) ||v||^2,
alpha = k/d.
```

This is the contractive random-k variant. It does not apply the `d/k` rescaling used by an unbiased Rand-k compressor. Both compressors retain the same number of coordinates.

## Run

Run from the source directory containing the new scripts:

```powershell
python train_component_ablation.py --device auto
python train_component_ablation.py --smoke --device auto
```

The smoke setting uses all five seeds, three training rounds, four clients including one Byzantine client, 256 training examples, and 128 test examples to check the implementation. Its figures are explicitly marked as a smoke test and are not paper results. The default output directory is `../runs_component_ablation/mnist_linear_cwtm_ipm`; smoke outputs use a separate directory.

The raw `component_ablation_results.json` saves each seed and variant separately, with initialization at round 0 and evaluations through the final round. Redraw the completed experiment with:

```powershell
python plot_component_ablation.py --input ../runs_component_ablation/mnist_linear_cwtm_ipm/component_ablation_results.json
```

The plotter requires every configured seed and all four variants to finish; it rejects partial checkpoints. It recomputes means and sample standard deviations from raw metrics rather than using saved averages, and exports `component_ablation.pdf` and `component_ablation.png`.

Per-round CSV and text logs are saved under paths such as `logs/seed_42/full/attempt_001.csv` and `logs/seed_42/full/attempt_001.log` inside the output directory. `per_seed_summary.csv` summarizes the individual runs. Timing records distinguish initialization, training updates, evaluation, and total elapsed time.

## Measurement and interpretation

The plotted objective is the empirical average over honest clients plus the L1 penalty. For the honest-client set `H` and each client's allocated dataset `D_i`, it is

```latex
J_{\mathcal H}(x)
= \frac{1}{|\mathcal H|}\sum_{i\in\mathcal H}
  \frac{1}{|D_i|}\sum_{z\in D_i}\ell(x;z)
  + \lambda\|x\|_1.
```

The parameter vector `x` includes the bias. Under the default configuration, the 11 honest clients contribute 33,000 sample entries. A training example present at several clients is counted at each occurrence: overlap multiplicity is retained rather than deduplicated. Thus this objective is not the empirical loss over the complete 60,000-example pool.

The second panel shows accuracy on the full test set. Bands are one sample standard deviation across the five seeds (`ddof=1`), not standard errors. Curves evaluate each chronological iterate `x_t`, including initialization, rather than the uniformly sampled output iterate used by the theoretical algorithm.

Communication rounds are matched, while gradient computation differs by design: Polyak uses one stochastic gradient per client update; the three STORM variants use two on the same minibatch. The raw logs separate training-update time from evaluation time, so wall-clock comparisons need not equal comparisons by communication round.

This experiment uses `lambda = 0.001` explicitly. Some earlier comparison configurations use `0.0001`, and their training-loss logs contain cross-entropy alone. Those old curves cannot be relabeled as the new regularized objective. The new linear classifier includes a bias, and its bias is regularized. IPM is used consistently; this experiment does not rely on the existing SF/LF branches whose implemented updates do not fully match their attack names or paper descriptions.

## Manuscript text

The following setup and caption describe the protocol without asserting any measured outcome.

```latex
\paragraph{Experimental setup.}
We conduct a component ablation on MNIST using a linear softmax classifier,
CWTM aggregation, and IPM attacks with strength $0.1$.
We use $n=20$ clients, including $f=9$ Byzantine clients, $T=1000$
communication rounds, batch size $8$, learning rate $0.01$,
$\beta=0.1$, $\lambda=10^{-3}$, and a compression ratio of $0.1$.
The training and test pools contain $60{,}000$ and $10{,}000$ examples.
With fixed partition seed $42$, each client independently samples
$3{,}000$ training examples uniformly without replacement (IID), allowing
overlap between clients. This allocation is reused across all variants
and five training seeds $\{42,43,44,45,46\}$; within each seed, variants
also share initial parameters and minibatch sequences.
We compare full MPROX with three variants that respectively replace
STORM with normalized Polyak momentum, the L1 proximal step with an
explicit L1 subgradient step, or Top-$k$ with unscaled contractive
random-$k$ compression. All other settings are fixed.
IPM replaces Byzantine uploaded EF21 increments by $-0.1$ times
the mean honest increment. Rounds are matched; Polyak uses one gradient
evaluation per client update and STORM uses two.
The reported objective is
$J_{\mathcal H}(x)=|\mathcal H|^{-1}\sum_{i\in\mathcal H}
|D_i|^{-1}\sum_{z\in D_i}\ell(x;z)+\lambda\|x\|_1$,
where $\mathcal H$ denotes honest clients; overlapping sample occurrences
are retained, and the L1 penalty includes both weights and biases.

\caption{Component ablation on MNIST with a linear model, CWTM
aggregation, and IPM attacks. Full MPROX is compared with variants
using Polyak momentum, an L1 subgradient step, or contractive random-$k$
compression, changing one component at a time. Left: the honest-client
empirical objective $J_{\mathcal H}$, including the L1 penalty and
retaining overlapping sample occurrences. Right: test accuracy.
Lines show means and shaded bands show one sample standard deviation
across five paired seeds ($42$--$46$, sample SD with $\mathrm{ddof}=1$).
Round $0$ is initialization; subsequent points evaluate chronological
iterates rather than a randomly selected output iterate.}
```
