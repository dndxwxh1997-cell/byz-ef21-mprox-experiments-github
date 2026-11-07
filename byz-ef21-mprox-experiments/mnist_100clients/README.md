# MNIST CNN 的 100 客户端准确率实验

此目录属于 GitHub 源码发布包。先在仓库根目录运行 `python scripts/download_datasets.py --target mnist_100clients` 准备数据，再进入此目录执行下列命令。

此包使用 100 个客户端，其中 45 个为拜占庭客户端，比例为 45%。统计通信轮次 round 和测试准确率 test_accuracy，比较五种方法、两种聚合器和四种攻击，三个配对种子共 120 次运行。

```bash
cd mnist_100clients
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

服务器环境需要 CUDA 版 PyTorch。数据准备后，官方四个 MNIST gzip 文件位于 `data/MNIST/raw/`，训练脚本直接离线读取。默认输出目录为 `results/mnist_cnn_100clients_round_accuracy/`，也可通过环境变量 `OUT` 指定其他目录。

## 数据与参数

使用前 10,000 个 MNIST 训练样本和前 1,000 个测试样本。图像采用 PIL bilinear resize 至 32×32，再转换为 FP32 并除以 255。原 `split_iid` 为每个客户端独立抽取 100 个不同样本，客户端之间允许重叠。数据划分 seed 和公共模型初始化 seed 分别为 42，训练种子为 42、43、44。抽样索引保存在 `client_indices.json`。

原单通道 CNN 使用两层卷积和两层全连接，共 268,362 个参数。batch size 为 10，训练 1,000 轮。每一轮原训练循环已执行一次测试，脚本直接保存每轮测试结果。第一条准确率对应完成第 1 轮更新后的模型。

| 方法 | 学习率 | 压缩器 | 其他参数 |
|---|---:|---|---|
| BR-CSGD | 0.005 | 无偏 Rand-k | 压缩比例 10% |
| BR-DIANA | 0.005 | 无偏 Rand-k | 压缩比例 10%，alpha=0.01 |
| Byz-VR-MARINA | 0.005 | 无偏 Rand-k | 压缩比例 10%，完整梯度刷新概率 0.1，完整梯度 batch size 64 |
| Byz-EF21-SGDM | 0.01 | Top-k | 压缩比例 10%，beta=0.1 |
| Byz-EF21-MPROX | 0.01 | Top-k | 压缩比例 10%，STORM beta=0.1，L1 proximal 系数 1e-4 |

原 BR-CSGD 和 BR-DIANA 的更新不应用 L1 项。Byz-VR-MARINA 和 Byz-EF21-SGDM 使用系数 1e-4 的 L1 次梯度，Byz-EF21-MPROX 使用同系数的 proximal 更新。

聚合器为 RFA 和 CWTM。RFA 使用 100 个向量的等权平滑 Weiszfeld 实现。CWTM 从每个坐标的两端各裁掉 45 个值，对剩余 10 个值求均值。攻击为 SF、IPM、LF-proxy 和 ALIE，前 45 个客户端为拜占庭客户端。IPM 强度为 0.1，LF-proxy 上传诚实消息均值的负值，ALIE 按原公式计算得到 z≈2.093280。

## 结果与绘图

每个种子目录下的 `metrics.csv` 只有 `round,test_accuracy` 两列，准确率按 0 到 1 保存。`training.log` 保留原训练过程日志，`manifest.json` 索引各运行、参数和完成或发散状态。

训练结束会自动生成八面板 `figures/test_accuracy_vs_round.pdf` 和 `.png`，纵轴为 Test Accuracy，横轴为 round。每个面板包含五种方法，曲线为三个种子的均值，阴影为样本标准差。`curves_by_seed.csv` 保存各种子的逐轮准确率，`curves_mean_sd.csv` 保存均值和标准差，便于重新配色或排版。

检测到非有限测试损失时会保存发散前的有效准确率并继续下一次运行。曲线汇总使用三个配对种子共同有效的轮次，截断处用 × 标记。若一个方法在某组中没有共同有效轮次，该曲线留空并保留图例。续跑会跳过已经记录的完成和发散运行，意外中断的单次运行从头开始。

重画时指定新的输出目录。

```bash
python -B plot_results.py --input results/mnist_cnn_100clients_round_accuracy/manifest.json --out figures_redraw
```

训练结束后，在服务器执行下列命令，再下载家目录中的压缩包。

```bash
cd ~/mnist_100clients
tar -czf ~/mnist_cnn_100clients_round_accuracy_results.tar.gz results/mnist_cnn_100clients_round_accuracy plot_results.py
ls -lh ~/mnist_cnn_100clients_round_accuracy_results.tar.gz
```
