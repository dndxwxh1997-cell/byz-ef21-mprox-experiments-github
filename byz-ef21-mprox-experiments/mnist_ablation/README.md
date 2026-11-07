# MNIST CNN component ablation

This portable entry point starts a fresh reproduction. It reuses the previously
extracted numerical core and the saved paired client indices. It does not require
historical result files or machine-specific source paths. Exact numerical
agreement with historical runs depends on the PyTorch/CUDA environment.

The four variants are Full MPROX, original-SGDM Polyak momentum, an L1 subgradient
update in place of the proximal update, and direct Top-k(STORM) upload with EF21
removed. The Polyak convention is v_new = beta*v_old + (1-beta)*grad_next.
The No-EF21 variant also uses Top-k for its initial server estimate, matching the
prior ablation definition.

Defaults are 20 clients, 9 Byzantine clients, batch size 10, 1,000 rounds, gamma
0.01, beta 0.1, L1 coefficient 1e-4 and unscaled Top-k at 10%. The grid combines
RFA/CWTM with SF/IPM/LF-proxy/ALIE and five paired seeds 42 through 46, for 160
runs. LF is the original negative-honest-message-mean proxy. ALIE, RFA and CWTM
follow the original numerical definitions.

The data are the first 10,000 MNIST training examples and first 1,000 test
examples, with PIL bilinear resize to 32×32 and FP32 /255. The supplied
reference_partition.json fixes 500 examples per client, with cross-client
overlap. Every variant uses the same model initialization and private client
minibatch generators for a given seed. The training objective is the average
honest-client empirical cross entropy, including the multiplicity of overlapping
examples, plus the same L1 penalty on all parameters and biases.

Install requirements and prepare the four official MNIST gzip files under
data/MNIST/raw. The repository's data preparation utility can populate this
directory. To share data prepared elsewhere, set DATA_ROOT to the directory
containing MNIST/raw.

```bash
cd mnist_ablation
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

Optional server check, using the same dataset and a short training horizon:

```bash
OUT=results/server_check CUDA_VISIBLE_DEVICES=0 bash run_all.sh --rounds 2 --aggregators CWTM --attacks IPM --seeds 42
```

Metrics are saved every 10 rounds plus rounds 0 and 1,000. Each seed has a
metrics.csv with the regularized objective, test accuracy, exact-zero sparsity
and measured times. Completed runs save final_model.pt at the final iterate
x_T. This runner records x_T curves and does not perform the historical
algorithm's separate terminal random-history output sampling.

Numerical divergence preserves the valid prefix and is recorded in the
manifest. Plotting uses the checkpoints shared by all configured paired seeds.
Unexpected errors stop the process. Restarting the same command skips completed
and recorded divergent runs. Interrupted attempts remain in separate attempt
directories, and a retry starts that individual run again.

The default figures are two eight-panel PDFs and PNGs, test_accuracy_vs_round
and train_objective_vs_round. curves_by_seed.csv and curves_mean_sd.csv preserve
the plotted values for later style changes.

```bash
python -B plot_results.py --input results/mnist_ablation/manifest.json --out figures_redraw
```

All saved paths inside the manifest are relative to the experiment output.
The historical MNIST scripts remain available in the original source archive.
