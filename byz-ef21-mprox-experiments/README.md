# Byz-EF21-MPROX experiments

Code for the original federated-learning experiments, MNIST component ablations,
sensitivity studies and communication measurements, and the CIFAR-10 / ResNet-20
extension.

| Directory | Experiment | Default run count |
|---|---|---|
| `original/` | Original main experiments and historical experimental scripts | 180 per main task with the original three aggregators |
| `mnist_ablation/` | Four final CNN variants, two aggregators, four attacks and five paired seeds | 160 |
| `mnist_sensitivity/` | Byzantine ratio, compression ratio, L1 strength, batch size and heterogeneity | 36 |
| `mnist_communication/` | Five baseline methods with 20 clients and communication accounting | 120 |
| `mnist_100clients/` | Five methods with 100 clients, saving round and test accuracy | 120 |
| `cifar10_ablation/` | Four variants with CIFAR-10 and ResNet-20 | 160 |
| `cifar10_baselines/` | Five baseline methods with CIFAR-10 and ResNet-20 | 120 |

Use Python 3.10 or 3.11 on the training server. Install a compatible CUDA build of
PyTorch and torchvision for that server, then install the dependencies from the
repository root.

```bash
python -m pip install -r requirements.txt
python scripts/validate_release.py
python scripts/download_datasets.py --dataset all
```

The dataset preparation script downloads and verifies official MNIST and CIFAR-10
archives and prepares the directories used by each experiment. Data downloads are
stored locally and ignored by Git. To prepare only one experiment, use the
`--target` option.

```bash
python scripts/download_datasets.py --dataset mnist --target mnist_ablation
python scripts/download_datasets.py --dataset cifar10 --target cifar10_baselines
```

Run each standalone experiment from its own directory. Set
`CUDA_VISIBLE_DEVICES` to select a GPU. Each command below is an independent
experiment.

```bash
cd mnist_ablation
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

Use the same command after entering `mnist_sensitivity`,
`mnist_communication`, `mnist_100clients`, `cifar10_ablation` or
`cifar10_baselines`. Each experiment writes its own `results/` directory,
per-seed records and plotting inputs. Its local README lists the settings,
output files and redraw commands.

The original main runner uses its original dependencies and interfaces. Explicit
arguments below select the recorded MNIST CNN settings. Replace `cnn` with
`linear` for the linear classification task.

```bash
cd original
CUDA_VISIBLE_DEVICES=0 python train_comparison.py \
  --dataset mnist --model cnn --epochs 1000 \
  --clients 20 --attack_num 9 --batch_size 10 \
  --data_ceil 10000 --test_ceil 1000 --out results/main_cnn
```

The original main script includes RFA, CWMed and CWTM. The standalone baseline
packages use RFA and CWTM. Their attacks are SF, IPM, the original LF message proxy,
and ALIE. LF-proxy sends the negative honest-message mean and leaves the training
labels intact.

The four final ablations are full MPROX, the original SGDM Polyak estimator,
L1-subgradient updates, and direct Top-k-compressed STORM uploads with EF21
recovery removed. `mnist_ablation/` provides a fresh runnable entry point that
reuses the extracted numerical implementation. The historical scripts in
`original/` are retained for inspection. Several of their ablation replay
commands depend on verified local result bundles and absolute artifact hashes,
so use the standalone entry point for a new run.

The MNIST server experiments select the first 10,000 training and 1,000 test
examples. Their legacy IID sampling permits cross-client overlap. With 20
clients there are 500 sampled examples per client. The 100-client extension uses
100 examples per client, with 45 Byzantine clients. The heterogeneity study uses
its own balanced disjoint IID control and matched label-Dirichlet partitions.
CIFAR-10 experiments use all 50,000 training and 10,000 test examples and a
balanced disjoint IID partition.

Communication records use the actual post-attack uploaded message and the
payload model in each package. The primary normalized quantity is
`B_T = sum_t sum_i b_(t,i) / n`, where n includes every client.
Training-round uplink uses `min(64 * nnz, 32 * dimension)` bits per message.
Initialization is recorded separately. The original MARINA implementation
uploads its accumulated estimator even when its internal increment uses Rand-k.
Timing fields describe a sequential single-GPU simulation.

`mnist_communication/` stores training and test accuracy and communication
records. Its historical interface has only a full-run wall-clock total.
`mnist_100clients/` stores each round's test accuracy. CIFAR-10 and standalone
MNIST ablation packages expose their additional metric and timing fields in their
local READMEs.

Original baseline updates are preserved, including the existing difference that
BR-CSGD and BR-DIANA omit L1 in their main server overrides. MARINA and SGDM use
L1 subgradients and MPROX uses the proximal update. See
`THIRD_PARTY_SOURCES.md` for implementation and attribution details.

This release contains source, plotting tools, reference partition indices and
dataset metadata. Generated runs, datasets, model weights, virtual environments
and caches are ignored by `.gitignore`. Source validation checks syntax and
release hashes. Experiment reproduction requires running the corresponding
training command on the server.

To upload, extract the release archive and commit its contents into your GitHub
repository.

```bash
git init
git add .
git commit -m "Add federated learning experiment code"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
