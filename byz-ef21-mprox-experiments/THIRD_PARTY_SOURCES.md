# Source provenance and implementation notes

The `original/` directory contains the existing distributed-learning project supplied for these experiments, including its federated-learning framework, models, data loaders, baseline methods and experiment scripts. The standalone experiment directories reuse numerical definitions from that project. Their module boundaries, data preparation and result logging were adapted for server execution. Source headers and attribution comments are retained in the relevant files.

The CIFAR-10 ResNet implementation credits Yerlan Idelbayev and the `akamaster/pytorch_resnet_cifar10` project. It implements the CIFAR ResNet architecture with Option A shortcuts. Its original header also acknowledges the influence of the torchvision ResNet implementation. [Upstream CIFAR ResNet source](https://github.com/akamaster/pytorch_resnet_cifar10/blob/master/resnet.py), [torchvision ResNet source](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py).

The supplied project did not contain a top-level license file. This release retains source attribution and does not assign a new project-wide license. Upstream source attribution and applicable upstream terms accompany the respective implementations.

## Reproducibility details

- RFA uses the original equal-weight Weiszfeld implementation. It starts at the arithmetic mean, floors distances at `1e-10`, permits at most 100 inner iterations and stops when the Euclidean displacement is below `1e-7`. The original stopping branch returns the preceding iterate. These experiments use this numerical approximation without an approximation certificate.
- BR-CSGD, BR-DIANA and Byz-VR-MARINA use unbiased Rand-k with retained coordinates scaled by `d/k`. Byz-EF21-SGDM and Byz-EF21-MPROX use unscaled Top-k. The standalone baseline adapter preserves the original MARINA upload of its accumulated estimate, so communication accounting follows that actual vector.
- `LF-proxy` denotes the original message-level attack. Byzantine clients upload the negative mean of honest messages. Training labels retain their original values. The ALIE coefficient follows the original formula and depends on the number of honest clients.
- The original comparison overrides for BR-CSGD and BR-DIANA omit the L1 regularization update. Byz-VR-MARINA and Byz-EF21-SGDM use the L1 subgradient, while Byz-EF21-MPROX uses the L1 proximal update. Experiment documentation identifies these inherited method definitions.
- The original MNIST `split_iid` independently samples each client's subset and permits overlap across clients. The matched heterogeneity study uses separate balanced disjoint partitions, as described in its experiment documentation. Dataset selection limits, seeds and reference partitions are recorded by the respective runners.

The experiment READMEs describe each package's runnable configuration. Saved configuration and result metadata determine the settings of an individual run.
