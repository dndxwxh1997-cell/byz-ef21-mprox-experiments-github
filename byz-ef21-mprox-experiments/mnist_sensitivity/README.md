# MNIST 敏感性实验

此目录属于 GitHub 源码发布包。先在仓库根目录运行 `python scripts/download_datasets.py --target mnist_sensitivity` 准备数据，再进入此目录执行下列命令。

本包只新增独立实验，不改写原 MNIST 主实验、CIFAR 实验或已有结果。本次交付没有运行实验入口、训练、模型前向、绘图或新分区生成；仅进行源码与数据文件的静态检查。实际运行请放在服务器上完成。

## 服务器一键运行

先按仓库根目录的说明准备 MNIST 四个原始 gzip 文件，再从仓库根目录执行：

```bash
cd mnist_sensitivity
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

可沿用已有 GPU PyTorch 环境；缺少依赖时先在服务器执行 `python -m pip install -r requirements.txt`。本包不需要旧项目、Transformers、Hugging Face、torchmetrics 或 torchvision。保留已安装的匹配服务器 CUDA 的 GPU PyTorch。

`run_all.sh` 先执行实验，再汇总并绘图。默认数据目录为本包 `data/MNIST`，默认结果目录为 `results/mnist_sensitivity`。可用 `DATA_ROOT=/path/to/MNIST`、`OUT=results/new_name` 和 `PYTHON=/path/to/python` 环境变量指定位置。不要把旧实验结果目录作为本实验输出目录。

## 固定设置

* 方法：完整 Byz-EF21-MPROX，即 STORM + EF21 差分压缩与累积恢复 + 不缩放 Top-k + 鲁棒聚合 + L1 proximal。
* 模型：原 MNIST CNN，输入 1 通道；原始 28×28 灰度图先经 PIL 双线性 Resize 到 32×32，再转为 [0,1] 浮点张量。两个卷积层为 16/32 通道，全连接层为 2048→128→10，共 268,362 个参数；没有 BatchNorm、数据增强或归一化。
* 选定样本在服务器数据准备阶段一次性转换并缓存，随后客户端和评估器复用这些张量，避免每个 batch 重复 PIL 变换；数据准备时间与各次训练耗时分开记录。
* 客户端 n=20；默认前 f=9 个客户端为 Byzantine；所有客户端每轮参与。
* 聚合器 RFA，攻击 IPM。恶意消息为 `-0.1 * mean(honest uploaded messages)`；f=0 时不修改任何消息。攻击后不再次压缩。
* RFA 沿用原等权 Weiszfeld 实现：均值初始化，距离下限 1e-10，最多 100 次，绝对迭代位移阈值 1e-7，停止分支保留上一次迭代值；没有几何中位数近似证书。
* 默认训练 1000 轮；学习率 gamma=0.01；STORM beta=0.1，公式为 `v_next = grad_next + 0.9*(v_old-grad_old)`，新旧梯度使用同一 minibatch。
* 默认 batch=10、L1 系数 lambda=1e-4、压缩比例 k/d=0.1。Top-k 保留 `max(1,floor(ratio*d))` 个绝对值最大的坐标，不缩放。
* 三个配对训练种子 42、43、44；模型初始化、客户端打乱随机流按种子配对；分区种子固定为 42。无调参、无提前停止。

### 数据规模

数据准备脚本获取 MNIST 全部 60,000 个训练样本和 10,000 个测试样本的原始文件，校验值记录在 `DATA_MANIFEST.json`。本实验默认使用训练集前 10,000 个、测试集前 1,000 个样本，与保存的原 MNIST CNN 设置一致。

这保留了原实验的可复核设置，并不据此确认论文所有 MNIST 图对应的运行来源。更改实际使用的数据规模会构成新的实验协议。

## 五组敏感性扫描与运行次数

| 因素 | 三个取值 | 其余参考设置 |
|---|---|---|
| Byzantine 数 f | 0、5、9，即 0%、25%、45% | batch=10，lambda=1e-4，比例10% |
| Top-k 压缩比例 | 5%、10%、20% | f=9，batch=10，lambda=1e-4 |
| L1 系数 lambda | 1e-5、1e-4、1e-3 | f=9，batch=10，比例10% |
| mini-batch 大小 | 5、10、50 | f=9，lambda=1e-4，比例10% |
| 标签异质性 | 匹配的 IID、Dirichlet-guided alpha=1、alpha=0.1 | f=9，batch=10，lambda=1e-4，比例10% |

前四组共享同一个旧 IID 参考点，实际只运行 9 套不同配置。异质性组另有 3 套统一分区流程的配置，共 **12 套配置 × 3 个种子 = 36 次运行**。同一参考运行在多个子图中显示，不重复训练。过去已经完成的其他实验结果不会自动混入本协议。

### 原划分与异质性组的匹配对照

前四组原样复用 `reference_partition.json`：每个客户端在 10,000 个训练样本池内独立抽取 500 个样本，客户端内部不重复、客户端之间允许重叠。该文件来自旧 MNIST 实验，不能将其描述为不重叠地分配全部训练样本。

异质性组单独使用三个**均衡、不重叠**的分区，各客户端恰好 500 个样本，10,000 个样本全部分配。匹配 IID 对照由种子 42 的随机排列与均分产生。标签异质性分区先对每个类别抽取 `Dirichlet(alpha * ones(20))` 权重，再通过迭代比例拟合（IPF）同时匹配每客户端 500 个样本和数据集真实类别总数，最后用确定性取整及残量最大流分配整数计数。

因此，异质性设置准确名称为 **balanced label-Dirichlet-guided partition**：alpha 控制初始类别分配权重，均衡约束会调整这些权重，不能宣称最终比例仍是未经调整的原始 Dirichlet 样本。分区元数据保存客户端标签直方图、标签熵及相对全局分布的 total variation，便于报告实际异质性。异质性子图只在这三个匹配分区之间比较，不能把旧允许重叠的 IID 参考点混入该子图。

## 指标与通信量

每 10 轮评估一次，包含 round 0 和最终轮。每个种子保存测试准确率、测试 CE、训练评估 CE、L1 范数与惩罚、`CE + lambda*L1`、参数精确零值比例、运行时间、梯度处理样本数、累计通信位数以及最终模型。

为避免改变 f 时因诚实客户端集合变化而改变评估样本，所有配置统一在固定的完整 10,000 个训练池样本上计算训练评估 CE。它是跨配置共用的评估指标，不宣称是旧重叠分区下诚实客户端经验目标的精确均值；与旧日志中对诚实客户端重复样本并集计算的诊断口径不同。只改变评估记录，不改变客户端梯度、STORM、EF21 或 proximal 更新。

正则化扫描中每个 lambda 对应不同的目标函数，不以不同 lambda 下 `CE + lambda*L1` 的大小直接判断优劣；主要比较测试准确率及参数稀疏率。batch 扫描保持训练轮数相同，同时保留耗时和梯度处理样本数，以免把不同计算量视为相同预算。

通信量严格使用：

\[
B_T=\frac{1}{n}\sum_{t=1}^{T}\sum_{i\in\mathcal A_t}b_{t,i},\qquad n=20.
\]

计数包括 Byzantine 客户端实际被服务器使用的攻击后消息。FP32 值与坐标索引各 32 bit，稀疏编码为 `64*nnz`，稠密编码为 `32*d`，默认 adaptive 取较小值；IPM 均值消息可能变稠密，按其实际支持集计数，不统一按 k 计费。初始化独立保存，不进入 B_T，B_0=0；不计下行、帧头、网络协议开销或重传。这是逻辑 payload 估计，不是实际网卡流量。原始单位为 bit/client，绘图使用十进制 Mbit/client。

保留 `--record-comm-curve` / `--no-record-comm-curve` 以及 `--target-accuracies` 接口。达标仅记首次观测到达到指定测试准确率的评估点，不插值、不提前停止；未达到的目标保留为未达标，不填造通信量或耗时。默认没有预设目标，可在服务器启动时追加，例如 `bash run_all.sh --target-accuracies 0.70 0.80`。

时间为单 GPU 顺序模拟 20 客户端的实际执行时间，不是分布式网络耗时。最终 checkpoint 保存最后一轮 x_T，不调用旧训练入口末尾的随机迭代点抽样；逐轮测试曲线与此终端抽样无关。

## 结果、绘图及恢复

所有运行保留逐轮指标与通信日志、分区元数据、配置/源码/数据哈希和最终模型。主图为五个子图的“最终测试准确率随参数变化”，显示三个种子的均值和样本标准差（ddof=1），并额外导出正则化组的稀疏率，以及测试准确率随 round / 累计通信量变化的曲线。原始 CSV/NPZ 保留，可后续改色重画，无需重新训练。

每次运行位于 `runs/配置ID/seed_种子/attempt_001/`，保存 `metrics.csv`、`rounds.jsonl`、`communication_clients.csv`、`targets.json`、`initialization_communication.json`（开启计量时）及 `final_model.pt`。完整默认运行有 36 次、3,636 条唯一原始评估记录；跨种子汇总有 1,212 行。按研究组引用的最终值表会重复列出共享参考点，这是同一运行的复用。

绘图目录包含 `sensitivity_final_accuracy.pdf/.png`、`regularization_accuracy_and_sparsity.pdf/.png`、`test_accuracy_vs_round.pdf/.png` 以及开启通信曲线时的 `test_accuracy_vs_communication.pdf/.png`。同时保存 `metrics_long.csv`、`metrics_mean_sd.csv`、`sensitivity_final_by_seed.csv`、`sensitivity_final_mean_sd.csv`、`curve_arrays.npz` 和 `plot_style.json`。

通信曲线按相同评估轮次跨种子配对，横坐标为该轮平均 B_T，纵坐标为准确率均值与样本标准差；没有在共同通信预算上插值。

重画示例（在服务器运行，输出必须为新的或空目录）：

```bash
python plot_results.py --input results/mnist_sensitivity/manifest.json \
  --out results/mnist_sensitivity/figures_v2
```

需要改色时，复制并修改生成的 `plot_style.json`，在上述命令中追加 `--style edited_style.json`。绘图程序只依赖 NumPy、Matplotlib 和通信辅助模块，不加载 Torch、MNIST 数据或训练模型。

只有同一源码、数据和配置的运行才能复用同一 OUT。已完成运行会验证后跳过，中断/失败的单次运行另建 attempt 从头重做，保留旧日志，不支持在某个种子的中间轮精确续跑。锁文件不自动删除；确认对应进程已退出后再处理。新增参数或改动源码时请选择新 OUT。

`python check_source.py` 校验发布源码。`python check_source.py --check-data` 额外校验已准备的 MNIST 原始文件。`DATA_MANIFEST.json` 保存官方数据校验信息。
