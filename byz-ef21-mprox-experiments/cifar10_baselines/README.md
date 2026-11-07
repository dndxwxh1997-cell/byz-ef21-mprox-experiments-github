# CIFAR-10 / ResNet-20：五种方法的独立服务器对比

此目录属于 GitHub 源码发布包。先在仓库根目录运行 `python scripts/download_datasets.py --target cifar10_baselines` 准备数据，再进入此目录执行下列命令。

本包新增于独立目录，不覆盖原 MNIST 实验、CIFAR 消融程序或任何已有结果。默认执行五种方法 × RFA/CWTM × SF/IPM/LF/ALIE × 三个配对种子，共 120 次训练。本次交付不在本地执行 CIFAR 训练。

## 运行

建议沿用此前服务器 conda 环境。将本目录或压缩包上传到旧消融目录的同级目录：

```bash
cd cifar10_baselines
python -B check_source.py
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

`run_all.sh` 优先使用本包 `data/CIFAR10`；不存在时自动复用同级目录 `../cifar10_ablation/data/CIFAR10`。也可以明确指定：

```bash
CUDA_VISIBLE_DEVICES=0 DATA_ROOT=../cifar10_ablation/data/CIFAR10 bash run_all.sh
```

已完整解压的数据通过 torchvision 校验后不会重新下载。结果写入本包 `results/cifar10_resnet20_baselines`。需要另建结果目录时使用 `OUT=results/new_name`，不要把已有消融结果目录传给 `--out`。

## 参数与复用范围

| 项目 | 默认值 |
|---|---|
| 数据 | CIFAR-10，50,000 训练 / 10,000 测试 |
| 预处理 | ToTensor，无增强、无标准化，沿用此前 CIFAR 消融 |
| 模型 | 用户指定源项目的原版 CIFAR ResNet-20，Option A，269,722 参数 |
| 划分 | 不重叠、均衡 IID；划分种子 42；20 客户端各 2,500 个样本 |
| Byzantine | 前 9 个客户端；总客户端 20 |
| 训练种子 | 42、43、44；五种方法及八组攻击/聚合组合配对使用 |
| 轮数 / batch | 1000 / 10 |
| 压缩 | k=floor(0.1d)=26,972；实际 k/d 约 9.99993% |
| BR-CSGD / BR-DIANA / Byz-VR-MARINA | 无偏 Rand-k；原主对比学习率 0.005 |
| Byz-EF21-SGDM / Byz-EF21-MPROX | 不缩放 Top-k；原主对比学习率 0.01 |
| DIANA shift 步长 | 0.01 |
| MARINA full-gradient 概率 | 每客户端每轮独立 p=0.1；全梯度批量 64 |
| SGDM / STORM beta | 0.1；具体旧/新权重约定保持原实现 |
| L1 参数 | lambda=1e-4；保留各原方法对正则项的实际处理，见下 |
| 评估 | 0、10、…、1000 轮；没有调参、没有提前停止 |

三个种子可以一起指定，例如 `bash run_all.sh --seeds 7 13 29`；必须恰好三个且不重复。配对表示同一划分、同一种子模型初始化、同一批量打乱随机流；MARINA 的全梯度分支不消耗随机 minibatch，因此各方法在同一轮使用的 batch 不一定相同，这是原算法的分支行为。

默认学习率来自原 `train_comparison.py::make_config`，不是新调参。可通过 `--gamma VALUE` 显式覆盖全部方法；本交付没有执行此覆盖。未采用 `train_comparison_impro.py` 中前三种方法固定 k=2 的设置。

## 原代码的真实行为与适配

原主对比不能直接整包导入：框架入口会连带导入旧模型/数据依赖、旧评估流程和硬编码保存路径，且其 ResNet 工厂不是本任务的 ResNet-20。因此适配器调用保存在 `original_sources/` 中的原算法方法，替换外围数据、BN 处理、聚合/攻击入口和结果记录。原文件副本及 SHA 保留，已有源文件不改写。

必须区分原主比较脚本的实际行为与论文中的通用方法名称：

* 原主比较的 BR-CSGD、BR-DIANA 扩展服务器更新没有 L1 项，即使配置中存在 prox_lam。
* Byz-VR-MARINA、Byz-EF21-SGDM 保持原 L1 次梯度更新；MPROX 保持 L1 proximal 更新。
* 为便于共同观察，五者均记录同一个 `train_objective = CE + lambda*L1(all trainable parameters)`，但这不表示五者都优化这个相同目标。未静默给原基线添加正则化或 proximal。
* MARINA 初始化和刷新计算整个客户端数据的梯度；随机分支使用同一 minibatch 上的新旧梯度差与 Rand-k。原 `client_upload` 每轮上传完整的 `g_new_vec`，不是只传压缩增量；这一行为保留，通信量按实际完整估计计算。不能将所有方法描述成“每轮只上传 10% 坐标”。
* CSGD/DIANA 没有初始化梯度上传；MARINA 初始化全梯度；两个 EF21 初始化一个 minibatch 梯度。初始化独立记录，不计入 B_T。
* 曲线与最终 checkpoint 使用每轮轨迹及最后的 x_T，保持此前 CIFAR 评测口径。原 MPROX 的 `train()` 在全部轮次测试结束后另抽取理论输出 x_hat 的操作不调用；它不影响这些逐轮曲线。仅供该终端抽样使用的历史缓存采用有界容器，不额外驻留 1001 个 GPU 模型向量。

Rand-k 为 `C(v)=(d/k)P_S(v)`，S 是均匀抽取的 k 个坐标，缩放 d/k，满足无偏及 omega=d/k-1。Top-k 直接保留绝对值最大的 k 个坐标，不缩放，收缩参数 alpha=k/d。二者压缩器参数的含义不同。

RFA 保持原均值初始化、等权、距离下限 1e-10、最多 100 次、绝对位移阈值 1e-7，以及停止分支返回上一次迭代值的行为；没有几何中位数近似证书。CWTM 每坐标两侧各去掉 9 个值。

攻击沿用原代码定义：SF 取恶意消息负值，IPM 为负 0.1 倍诚实消息均值，LF 为负诚实消息均值代理（不翻标签），ALIE 为诚实均值加原逆正态近似系数乘样本标准差。攻击作用于实际上传消息，不对攻击后的向量重新做 Top-k/Rand-k。

## BatchNorm、通信和时间

BN 沿用此前 CIFAR 消融：梯度计算使用 train-mode 当前 batch 统计量，计算后恢复 running buffers，affine 参数可训练。评估复制模型，在固定种子 424242 选出的 1024 个诚实训练图像上校准 BN，再测试；不使用测试图像校准，不写回优化模型。全梯度也使用相同缓冲恢复原则。评估器访问训练图像属于离线 benchmark 假设。

通信量严格为 `B_T = sum_{t=1}^T sum_{i in A_t} b_ti / n`，分母固定总客户端数 20，包含 Byzantine 上传；不含初始化、下行和报头。FP32 值占 32 bit，索引占 32 bit；稀疏编码 `64*nnz`，稠密编码 `32*d`，默认无损 adaptive 取较小值。逐条按攻击后实际消息计费，MARINA 的完整估计和变稠密的攻击向量均如实统计。这是逻辑载荷模型，不是网卡测量。

原始单位为 bit/client，通信图横轴显示十进制 Mbit/client。五种方法的通信曲线按相同评估轮次配对，横坐标为三个种子 B_T 的均值；没有在相同通信预算上进行插值。

保留 `--record-comm-curve` / `--no-record-comm-curve` 和 `--target-accuracies 0.60 0.70 0.80` 接口。达标只记第一次观测到达到目标的评估点；未达到则记录 right-censored，不编造通信量或时间。默认达标目标由 run_all.sh 设置；直接运行 Python 时可显式传入。

`algorithm_seconds` 含原算法初始化梯度与数值步骤，MARINA 全梯度刷新计算会如实计时；不含评估/通信记账。`accuracy_observed_wall_seconds` 截至本次 BN 校准和测试完成，用于达标耗时。数据准备单独计时。仍是单 GPU 顺序模拟 20 客户端，不是真实网络分布式时间。

## 原始结果与重画

每个种子保留 `metrics.csv`、逐轮 `rounds.jsonl`、逐客户端 `communication_clients.csv`、`targets.json`、初始化通信记录及最终训练/BN 校准模型。路径为：

```text
results/cifar10_resnet20_baselines/
  manifest.json
  partition.npz / partition.meta.json
  runs/rfa_sf/br_csgd/seed_42/
    result.json
    attempt_001/metrics.csv ... final_training_model.pt final_evaluation_model.pt
  figures/
    metrics_long.csv / metrics_mean_sd.csv / curve_arrays.npz
    targets_by_seed.csv / targets_summary.csv
    test_accuracy_vs_round.pdf / .png
    train_objective_vs_round.pdf / .png
    test_accuracy_vs_communication.pdf / .png
    plot_style.json / export_provenance.json
```

1000 轮、每 10 轮评估时，完整实验应有 120 次运行、12,120 条原始评估记录、4,040 条均值/标准差记录。图中阴影为三个种子的样本标准差（ddof=1），不是标准误。

修改绘图颜色只需复制编辑生成的 `plot_style.json` 中 `methods` 项，再运行：

```bash
python -B plot_results.py --input results/cifar10_resnet20_baselines/manifest.json \
  --style edited_style.json --out results/cifar10_resnet20_baselines/figures_v2
```

绘图只需 numpy/matplotlib、communication.py、plot_results.py 和原始结果树；不需 CIFAR 数据、Torch 或 GPU。原图不覆盖。`run_all.sh` 用于完整组合；部分方法/攻击的小测试请直接运行 `run_experiments.py`，不要交给要求完整 120 次的绘图器。

同一目录可验证并跳过已完成运行，中断种子新建 attempt 从头运行，不覆盖前一次日志。源文件/配置/数据变化要求新 OUT。锁文件不自动删除，确认原进程退出后才可处理。已完成的旧 160 次消融结果不自动混入本实验。
