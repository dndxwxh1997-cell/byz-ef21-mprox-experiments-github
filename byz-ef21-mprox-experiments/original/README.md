# 分布式学习项目

联邦学习 Federated Learning
- FedAvg
- FedProx
- Scaffold
- Scaffnew
- FedADMM
- FedDR
- FedMiD
- FedDA
- FedZhang
- FedAsync
- FedComp
- FedCompSkip

去中心化学习 Decentralized Learning
- DSGD
- DSGT
- DeFedProxSGTM

集中式学习 Centralized Learning（暂无）

## 操作流程

1. git clone 或 下载项目源代码到本地，假设项目目录为 <root_dir>
2. 项目下新建模型存放目录 <root_dir>/pretrain
3. 根据 <root_dir>/requirement.txt 文件安装python依赖（包版本并不需要完全一致）
4. 修改 <root_dir>/config.py 全局配置文件，修改 PROJECT_DIR = <root_dir>
5. 运行 <root_dir>/train.py 训练模型，请根据需要自行调整
6. （可选）运行 <root_dir>/test.py 测试模型，请根据需要自行调整

## 常见问题

1. 执行训练任务，需要指定数据集、模型、算法框架，三者之间并非完全解耦合。如果遇到代码执行报错，请参考 <root_dir>/train.py 进行调整，我们仅提供算法框架的基本调用逻辑
2. 执行重量级任务时，建议将工程代码放到服务器上运行，并尽量利用 **GPU** 加速计算。Linux系统上提交后台运行的代码，请参考 <root_dir>/train.sh。
3. 算法中的 SGD，均为 **mini-batch SGD (mini-BGD)**。如果需要执行严格的 SGD，请设置参数 config['local_batch'] = 1。如果需要执行全梯度 BGD，请设置参数 config['local_batch'] = 本地数据集大小。
4. 算法中的单次梯度下降，实际执行时大多为单轮梯度下降（将本地数据集全部运行一遍），最终效果为**X**次梯度下降。如果需要严格仿真单次梯度下降效果，请搜索算法中的注释 **# 严格做一次梯度下降**，将注释处的 **# break** 恢复。更进一步，如果要需要严格仿真 SGD，则还需要进一步设置参数 config['local_batch'] = 1。
5. 算法中涉及的 非光滑项近端算子/差分隐私/拜占庭攻击/异步延迟性系数 等，考虑到参数的复杂度，并没有对外暴露参数设置入口。请进入算法中手动选择合适的逻辑，并适当修改参数。
6. <root_dir>/utils 目录下提供了很多常用工具，基本可以满足分布式优化研究中的实验需求。


## 对比试验参考

- 模型选择：Linear/MLP/CNN/ResNet
- 数据集选择：A9A/MNIST/EMNIST/FMNIST/FEMNIST/CIFAR10/CIFAR100
- 客户端数量：10/20/50/100/300/500
- 数据分布：iid/non-iid (label/quality/quantity/feature skew)
- 安全策略：差分隐私/拜占庭攻击
- 通讯压缩：客户端采样激活/本地K次迭代/TopK量化压缩（可选残差变量控制）
- 超参数设置：本地迭代轮次/迭代步长/近端项系数/惩罚项系数


## 相关文献

Communication-Efficient Learning of Deep Networks from Decentralized Data

Federated Optimization in Heterogeneous Networks

SCAFFOLD: Stochastic Controlled Averaging for Federated Learning

ProxSkip: Yes! Local Gradient Steps Provably Lead to Communication Acceleration! Finally!

FedADMM: A Robust Federated Deep Learning Framework with Adaptivity to System Heterogeneity

FedADMM: A Federated Primal-Dual Algorithm Allowing Partial Participation

Asynchronous Federated Optimization

Rényi Differential Privacy

Distributed Stochastic Gradient Tracking Methods

Federated Composite Optimization


## 参考代码

https://github.com/liboyue/Network-Distributed-Algorithm.git

https://github.com/rbycntj/decentralized_federated_learning.git

https://github.com/WenkeHuang/MarsFL.git

https://github.com/HAIRLAB/DeceFL.git

https://github.com/rong-dai/DisPFL.git

https://github.com/zsk66/FLAME.git

https://github.com/YonghaiGong/FedADMM.git

https://github.com/ShaShengYang/Asynchronous-Federated-Learning.git

https://github.com/TsingZ0/PFLlib.git

https://github.com/GwenLegate/femnist-dataset-PyTorch.git