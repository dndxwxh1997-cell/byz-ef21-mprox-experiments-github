# MNIST CNN 通信量与训练准确率

此目录属于 GitHub 源码发布包。先在仓库根目录运行 `python scripts/download_datasets.py --target mnist_communication` 准备数据，再进入此目录执行下列命令。

把 ZIP 上传到 Linux 服务器，在有 CUDA 版 PyTorch 的环境中执行。

```bash
cd mnist_communication
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

数据准备脚本将官方 MNIST gzip 文件放入 `data/MNIST/raw/`，训练脚本直接离线读取。默认输出位于 `results/mnist_cnn_communication/`。用相同命令续跑时会跳过已完成的运行，中断时正在进行的单次运行从头开始。若要指定另一个结果目录，请设置 `OUT`。如需用较少组合检查服务器环境，请使用不同的输出目录。

若某个种子出现非有限的测试损失或训练评估 logits，脚本会保存该次运行的有效记录，在 `manifest.json` 中标记 `diverged` 和首次检测轮次，再继续下一次运行。续跑会跳过已标记的发散运行。绘图的均值和标准差只使用各方法的所有种子共同有效的轮次，截断处用 × 标记。原始 CSV 保留每个种子各自的有效记录。

```bash
OUT=results/smoke CUDA_VISIBLE_DEVICES=0 bash run_all.sh --rounds 2 --aggregators CWTM --attacks SF --seeds 42
```

## 实验设置

复用 `runs/exp8/experiment_results.json` 中记录的 MNIST CNN 设置和 `train_comparison.py` 的方法参数。MNIST 取前 10,000 个训练样本和前 1,000 个测试样本，灰度图 resize 至 32×32。20 个客户端，其中 9 个拜占庭客户端，每个客户端独立从训练样本池抽取 500 个不同样本，客户端间允许重叠。公共数据划分和模型初始化分别固定为 seed 42，训练种子 42、43、44。batch size 为 10，训练 1,000 轮。原历史结果文件没有存储划分索引或初始权重，这次运行的索引保存在 `client_indices.json`。

五个原方法 × RFA/CWTM × SF/IPM/LF-proxy/ALIE × 三个种子，共 120 次运行。BR-CSGD、BR-DIANA、Byz-VR-MARINA 沿用无偏 Rand-k 和学习率 0.005。Byz-EF21-SGDM、Byz-EF21-MPROX 沿用 Top-k 和学习率 0.01。压缩比例均为 10%。DIANA 的 alpha 为 0.01，MARINA 的完整梯度刷新概率为 0.1，EF21 两种方法的 beta 为 0.1。原代码中 MARINA 和 SGDM 使用系数 1e-4 的 L1 次梯度，MPROX 使用同系数的 proximal 更新，BR-CSGD 与 BR-DIANA 的更新沿用原实现，未应用 L1 项。LF-proxy 上传诚实消息均值的负值，训练标签保持原样。

训练框架、五种算法、模型和数据划分工具来自原代码。原聚合、攻击和参数定义从 `train_comparison.py` 提取至 `legacy_comparison.py`。原训练循环和每轮测试保留，新增两处观测由 `run_experiments.py` 的 mixin 实现。

## 指标和文件

- 横轴为平均每客户端累计上行 bits。每轮在攻击替换后按实际消息的非零元素计费。稀疏格式每个非零坐标用 32-bit 值及 32-bit 索引，密集格式每个坐标用 32 bits，计两者中较小者。逐轮所有客户端的 bits 累计后除以 20。图从 0 开始，初始化单独记录，下行与协议开销不计入。原 MARINA 每轮发送累积估计向量，按该向量计费。
- 纵轴为全局 CNN 在固定的前 10,000 个 MNIST 训练样本上的分类准确率，每个样本计一次。由于原客户端抽样允许重叠，评估池包括未分配到客户端的样本。默认在第 0 轮、每 10 轮和最后一轮记录。MPROX 的最后一个点在原算法选取随机历史输出之前记录。每条线在相同轮次上对横纵坐标分别求种子均值，阴影是准确率的样本标准差。
- 每次运行的 `metrics.csv` 含训练准确率和采样点的累计 bits，`communication_by_round.csv` 含所有轮次的通信统计，`initialization_communication.json` 含单列初始化预算。各运行和设置由 `manifest.json` 索引。
- `figures/` 下有 `train_accuracy_vs_communication.pdf` 和 `train_accuracy_vs_communication.png`。可用同目录的 `curves_by_seed.csv` 和 `curves_mean_sd.csv` 重绘。

下载完整结果可在项目目录执行下列命令，然后下载家目录中的压缩包。

```bash
tar -czf ~/mnist_cnn_communication_results.tar.gz results/mnist_cnn_communication plot_results.py
```

重画时给绘图脚本指定新的输出目录。

```bash
python -B plot_results.py --input results/mnist_cnn_communication/manifest.json --out figures_redraw
```
