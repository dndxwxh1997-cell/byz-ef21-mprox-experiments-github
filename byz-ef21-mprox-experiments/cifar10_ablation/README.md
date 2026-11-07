# CIFAR-10 / ResNet-20 组件消融：服务器独立代码包

此目录属于 GitHub 源码发布包。先在仓库根目录运行 `python scripts/download_datasets.py --target cifar10_ablation` 准备数据，再进入此目录执行下列命令。

本包新建于独立目录，不导入、不改写原 MNIST 实验或已有结果。仅复用原算法的数值更新公式，并完整复制用户指定项目中的 `resnet.py` 为 `model_resnet20.py`，保留原来源及作者署名。模型输入 3×32×32，BasicBlock 数目 `[3,3,3]`，Option A shortcut，10 类输出，269,722 个可训练参数。

**交付时未执行训练、前向、数据下载或 CUDA 验证。仅进行了源码审查与静态语法检查。包内没有 CIFAR-10 实验结果。**

## 服务器环境与一键运行

建议使用 Python 3.10 或 3.11。先根据服务器 CUDA 环境安装匹配的 GPU 版 PyTorch 和 torchvision，再安装其余依赖。包本身只依赖 requirements.txt 中的四个库，不需要原项目、Windows 路径、Transformers、Hugging Face 或联网服务账户。

```bash
cd cifar10_ablation
python -m pip install -r requirements.txt
python -B check_source.py
CUDA_VISIBLE_DEVICES=0 bash run_all.sh
```

正式160次运行前，可先在服务器上用**单独目录**做短程运行兼容性检查；下列命令不属于正式实验或调参：

```bash
python -u -B run_experiments.py --download --out results/server_sanity \
  --aggregators CWTM --attacks IPM --variants full --seeds 42 \
  --rounds 2 --train-limit 2000 --test-limit 256 \
  --bn-calibration-size 128 --train-eval-limit 256 --eval-every 1
```

这个短测只产生一个运行，不能交给要求完整八组五种子的正式绘图器。本机交付阶段没有执行此命令；它用于服务器上确认 CUDA、依赖和确定性算子的实际运行兼容。

`run_all.sh` 依次训练完整 160 次运行，然后生成图表和汇总。默认首次下载 CIFAR-10 到包内 `data/CIFAR10`；已有数据时校验后复用。也可以直接运行 Python 命令，去掉 `--download` 即要求数据已经存在。

```bash
python -u -B run_experiments.py \
  --data-root /path/to/CIFAR10 \
  --out results/cifar10_resnet20 \
  --device cuda --record-comm-curve \
  --target-accuracies 0.60 0.70 0.80

python -B plot_results.py \
  --input results/cifar10_resnet20/manifest.json \
  --out results/cifar10_resnet20/figures
```

独立的新输出目录用于改变配置；同一目录只允许相同源码、数据和协议的恢复运行。Linux 脚本可通过 `PYTHON` 和 `OUT` 环境变量指定解释器及输出目录；使用脚本时通过 `OUT` 改目录，不在尾部重复 `--out`。

```bash
# 关闭“准确率 vs 通信量”曲线，仍保留三个目标准确率的通信和时间统计
OUT=results/targets_only bash run_all.sh --no-record-comm-curve

# 改变预先指定的准确率目标；0.70 表示 70%
OUT=results/other_targets bash run_all.sh --target-accuracies 0.50 0.65 0.75

# 通信曲线和达标统计都关闭；仍记录准确率/round、目标值、最终模型
OUT=results/no_communication bash run_all.sh --no-record-comm-curve --target-accuracies
```

两者都关闭时不会为通信计量执行逐消息 nnz 统计：相关指标列留空，客户端通信 CSV 只有表头，也不会生成初始化通信 JSON。

默认使用一个 GPU、一个训练进程，按顺序模拟20个客户端。`--loader-workers` 是**每个客户端**的 DataLoader 进程数，默认0；不要把这个单机模拟器误认为分布式 RPC 实现。不要让两个进程同时写同一输出目录。

## 固定实验设置

| 项目 | 默认设置 |
|---|---|
| 四版本 | `full`、`polyak`、`subgradient`、`no_ef21` |
| 聚合器 | RFA、CWTM |
| 攻击 | SF、IPM、LF、ALIE |
| 配对种子 | 42、43、44、45、46 |
| 客户端 / Byzantine | 20 / 9，恶意客户端编号0–8 |
| 训练轮数 / 本地 batch | 1000 / 10 |
| gamma / beta / L1 lambda | 0.01 / 0.1 / 0.0001 |
| 压缩 | 不缩放 Top-k，比例0.1，k=floor(269722×0.1)=26972 |
| 测试频率 | 第0轮及每10轮；最后一轮总会评估 |
| 数据 | CIFAR-10 全部50,000训练 / 10,000测试 |
| 预处理 | ToTensor，RGB 32×32；无随机增强、无额外归一化 |
| 划分 | partition_seed=42 的均衡互斥 IID 随机划分，全部样本分配，每客户端2500 |
| BN校准 | 固定1024张诚实训练图像，seed=424242，batch=128 |
| 超参数搜索 | 无；四版本共用同一配置 |

这是新数据集上的新划分，**不是旧 MNIST 的重叠客户端划分**。八组合、四版本、五种子共用同一组分区和校准索引；每个种子的初始化参数、客户端小批量序列也在所有组合中配对。保存 `partition.npz`、元数据和 SHA；运行过程中逐种子核对初始化参数 SHA。

可通过 `--rounds`、`--batch-size`、`--gamma`、`--beta`、`--l1-lambda` 等统一改变整个新实验的参数；不会为单个版本单独调参。当前协议固定 n=20、f=9，避免修改客户端数时仍误用旧 ALIE 配置。默认使用全量诚实训练样本计算评估目标；`--train-eval-limit` 可指定所有方法共用的固定子集，0代表全量，必须在论文中如实报告。

## 四个版本的数学定义

* 完整方法：STORM + EF21 差分压缩/累积恢复 + Top-k + 鲁棒聚合 + L1 proximal 更新。
* Polyak：仅把 STORM 换为原 Byz-EF21-SGDM 的 `v_new=0.1*v_old+0.9*grad_next`，其余不变。
* 次梯度：保持相同 L1 正则项，仅用 `x_next=x-gamma*(g_agg+lambda*sign(x))` 代替 proximal；`sign(0)=0`。
* 去 EF21：保留 STORM、Top-k、鲁棒聚合和 proximal，上传 `TopK(v_new)`；服务器覆盖消息状态，不进行差分压缩或累积恢复。初始消息也为 `TopK(v0)`。其余三个版本上传未压缩初始梯度；初始化不攻击。

STORM 的旧/新模型梯度在同一个 batch 上计算；L1 项只作用于服务器模型更新，不在估计器中重复加入。所有可训练参数（含偏置及 BN affine）都参与同一个 L1 项。

RFA 完全保留原实现：等权、均值初始化、距离下限1e-10、最多100次、位移小于1e-7停止，停止分支返回上一迭代值；没有近似证书。CWTM 每坐标上下各截去9个值。

攻击仍作用于上传消息：SF取各恶意消息的负值，IPM为负0.1倍诚实均值，LF为负诚实均值的既有消息代理（不翻标签），ALIE使用诚实均值和样本标准差，保留原逆正态近似计算。计量时不对攻击后的消息再次Top-k，也不改变攻击向量。

## BatchNorm 的明确处理

训练仍使用标准 train-mode BN 的当前 batch 统计量，BN affine 可训练。每次梯度 forward/backward 后恢复 running_mean、running_var、num_batches_tracked，避免 STORM 两次前向与 Polyak 一次前向产生不同的持久状态副作用。训练模型的 BN buffers 不进行每轮聚合或传输。

每次评估复制全局模型，用同一组固定的**诚实训练图像**、无梯度重置和校准 BN，再切换 eval 测试；同一个校准副本也用于训练评估 CE。校准只属于离线 benchmark 评测，评测器能够访问这些训练图像；这不是“无中心数据访问”的真实部署协议。不使用测试图像校准，不把校准结果写回训练模型。

训练目标日志明确为：**固定诚实训练样本上，统一校准后的推理模型 CE + lambda×L1(全部参数)**。它是四版本共用的评估指标，不冒充 train-mode BN 随机 oracle 的精确全梯度目标。旧 MNIST 的 eval-mode“真梯度误差”诊断没有直接移植，避免计算不同目标之间的伪误差。

最后同时保存 `final_training_model.pt` 和 `final_evaluation_model.pt`。后者包含固定校准后的 BN buffers，重现论文中的测试预测时应使用它。checkpoint 保存 state_dict 和元数据，不序列化整个模型对象；源码的模型工厂为 `resnet20(num_classes=10)`。

## 通信量：严格使用用户指定公式

\[
B_T=\frac{1}{n}\sum_{t=1}^{T}\sum_{i\in\mathcal A_t}b_{t,i}.
\]

* 分母固定为**总客户端数 n=20**，不是诚实客户端数或活跃客户端数。
* 当前所有客户端每轮参与；通信账本本身支持 A_t 是子集。Byzantine 上传也计入。
* b_ti 是实际被服务器使用的攻击后向量，在明确编码模型下的上传 payload 位数。FP32数值32bit，坐标索引32bit；稀疏编码省去零值，`64*nnz` bit；稠密编码为 `32*d` bit。
* 默认 `--comm-encoding adaptive` 选择二者较小值；也支持统一 `sparse` 或 `dense`。这只是同一数值向量的无损载荷编码，不重新压缩或改变攻击。
* B_T 从第1轮开始累计，**B_0=0**。初始化和下行不进入 B_T；初始化另外保存 `initialization_communication.json`。
* 单位原始保存为 bit/client；绘图中 Mbit/client 为 B_T/1,000,000。不是 byte、MiB，也没有再除以轮数 T。
* 同时保留每条消息的 nnz、编码、位数和诚实/恶意标记，及每轮/累计总位数，便于审计重算。

这是逻辑有效载荷估计。当前没有真实 socket/RPC 传输，不计帧头、网络报头、重传、攻击 oracle 获取诚实消息的额外通信，也不把模型文件大小、数据读取或显存大小当作上传量。IPM/LF/ALIE 可能把支持集扩展到超过k，不能把它们全部按固定10%预算计费。

完整一轮更新及其上传完成后才评估 x_t，与旧循环顺序一致；该评估点的 B_T 包含当时已经完成的全部上传，不调整成另一个理论消息时序。

## 达标通信量与时间

`--target-accuracies` 接受[0,1]的多个目标。只记录首次**观测到**达到目标的评估点，不插值、不提前停止训练，同时记录前一次评估点，因此每10轮测试得到的是首次观测达标，不是精确的最早达标轮。

* `communication_B_T_bits`：该时刻按公式计算的累计平均上行位数。
* `algorithm_seconds`：模型/engine构造、初始梯度计算和数值更新的同步耗时；不含评估和消息nnz记账。
* `accuracy_observed_wall_seconds`：从本次运行的模型设置开始，到当前 BN 校准和测试刚结束，包含之前的评估/日志开销；不含当前随后进行的训练目标 CE 评估。达标记录中的 `wall_seconds` 使用这个时间。
* metrics 中的 `wall_seconds`：当前完整评估结束时间，包含当前训练目标 CE 计算。
* BN校准、测试、训练目标评估耗时分别累计保存。共享数据准备时间记录在 manifest，不重复计入每个种子的计时；最后保存 checkpoint 的耗时另计入 run 总时间。

CUDA边界进行同步；这些时间仍是服务器上顺序模拟的实际执行时间，不是真实分布式端到端网络时间。

未达标保存 `reached=false`、`right_censored=true`，通信/达标时间为 null，保留最后准确率与轮数。汇总同时报告达标种子数、达标率；均值和标准差明确只针对达标种子，不把它们假装成全部5种子的结果。

## 输出、恢复与改色

```text
results/cifar10_resnet20/
  manifest.json
  partition.npz / partition.meta.json
  runs/rfa_sf/full/seed_42/
    result.json                  # 当前attempt索引
    attempt_001/
      metrics.csv                # 目标值/accuracy/round/B_T/各项时间
      rounds.jsonl               # 每轮更新和通信总账
      communication_clients.csv  # 每客户端每轮位数
      initialization_communication.json
      targets.json
      final_training_model.pt
      final_evaluation_model.pt
      result.json
  figures/
    metrics_long.csv / metrics_mean_sd.csv / curve_arrays.npz
    targets_by_seed.csv / targets_summary.csv
    test_accuracy_vs_round.pdf / .png
    train_objective_vs_round.pdf / .png
    test_accuracy_vs_communication.pdf / .png  # 开启时
    plot_style.json / export_provenance.json
```

同一命令重新运行会验证已完成运行的文件SHA并跳过它们。失败/中断的运行从头重做该种子，另建 attempt_002 等目录，不覆盖原始日志；不支持某个种子内部精确续接到中断轮。正常中断/SIGTERM会保存状态和释放锁；SIGKILL、掉电等可能留下 `.run.lock`，**确认原进程已退出后**再手动删除该锁文件。其他文件保留。

### 输出目录非空但没有 manifest.json

如果启动时出现 `Use a new/empty output directory`，说明所选目录非空且没有可识别的实验清单。本次调用会在训练开始前停止，不能据此判断目录里的文件是否有用。可用 `ls -la results/cifar10_resnet20` 只读查看内容。

最快的处理是选一个尚未使用的新目录，其他实验参数不变，也不删除旧文件：

```bash
CUDA_VISIBLE_DEVICES=0 OUT=results/cifar10_resnet20_run2 bash run_all.sh
```

新版入口额外识别一个可安全恢复的准备状态：目录中**恰好只有**完整的 `partition.npz` 和 `partition.meta.json`，而没有manifest。这可能是分区保存完成、清单创建之前中断留下的状态；程序先核对SHA、完整分区索引、校准索引和设置，完全一致才继续，不重新覆盖分区。只有一个分区文件、其他不明文件/目录或锁文件时，仍拒绝使用并显示具体原因。存在manifest时，必须属于本实验且分区文件齐全，再执行原有协议/SHA检查。

请保留已经启动实验所用的源码版本：源文件SHA属于恢复协议的一部分，更新程序后不要直接混入旧版本已经开始训练的目录。本次目录保护修复没有改变模型、优化、攻击、BN或通信公式。

通信图按相同评估轮次对五个种子配对，横轴画这些种子在该轮的平均 B_T，纵轴均值及样本标准差；它不冒充“在完全相同通信预算上插值对齐”的结果。每个种子的原始坐标全部另存，后续可自行选择更复杂的预算对齐方法。

图形默认2×4、底部统一图例、字体与刻度加粗。要改色，复制并编辑结果中的 plot_style.json，然后在新的输出目录重画：

```bash
python -B plot_results.py --input results/cifar10_resnet20/manifest.json \
  --style edited_style.json --out results/cifar10_resnet20/figures_v2
```

英文实验设置与图注见 `EXPERIMENT_SETTING.tex`。`SOURCE_MANIFEST.json` 保存发布源码的 SHA256，可通过 `python check_source.py` 校验。
