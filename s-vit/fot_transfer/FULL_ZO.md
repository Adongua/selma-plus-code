# CIFAR-10 明文全参数零阶微调

分层更新、正负扰动共享前缀与方向核验见[两次前向的 LOZO 分层实验](LOZO_SCOPE.md)。

复用已保存的全参数快照，检查不同批次的损失差和真实方向导数，见 [LOZO 跨批次信号和梯度诊断](LOZO_SIGNAL.md)。

在同样的两次训练前向预算下对比原 LOZO、低秩 Momentum 和 Nesterov，见 [LOZO 动量实验](LOZO_MOMENTUM.md)。

用独立训练批次检验历史方向能否改善零阶更新，见 [LOZO 历史方向诊断](LOZO_GUIDANCE.md)。

固定混合系数，在原 LOZO 的训练预算下检验历史引导的连续更新效果，见 [Guided LOZO 全参数训练](LOZO_GUIDED.md)。

使用同一个蒸馏 ViTLite、相同的初始分类头和训练顺序，比较 MeZO、LOZO、Subspace-MeZO。先验证明文效果，再评估三方全参数更新开销。训练不读取官方测试集。原 FoT、ZO-Muon 和三方入口均保持原样。

## 服务器运行

复用 [CIFAR-10 划分及分类头](README.md) 和之前的蒸馏权重。脚本从 `~/home/datasets`、`~/home/tmp` 和仓库中的 `mpcvit` 读取输入。沿用分类头记录的明文 GeLU 策略，核对归档、划分、源模型、学生及分类头哈希。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_full_zo.sh smoke &&
bash s-vit/fot_transfer/run_full_zo.sh screen
```

| 阶段 | 方法与随机种子 | 每组更新 | 每组训练批前向 | 验证 |
|---|---|---:|---:|---|
| smoke | 三种方法，20261107 | 4 | 8 | 100 张，投影在第 3 步刷新 |
| screen | 每种方法 3 档学习率，20261107 | 1,200 | 2,400 | 每 600 步评估全部 5,000 张 |
| confirm | 每种方法固定筛选出的学习率，20261108、20261109、20261110 | 4,800 | 9,600 | 每 1,200 步评估全部 5,000 张 |

`screen` 共 9 组、21,600 次训练批前向。每组独立从同一份初始权重出发。先检查各组的验证 Top-1、CE、训练子集及越界情况。确认值得扩展后再运行 `confirm`，它为每种方法选择筛选末步平均 Top-1 最高的学习率，打平时优先较低的 CE，再优先较小的学习率。使用新种子从头训练，沿用同一验证集。也可指定 `--methods subspace-mezo` 仅复核一种方法。

```bash
bash s-vit/fot_transfer/run_full_zo.sh status screen
# 看完初筛结果后再执行
bash s-vit/fot_transfer/run_full_zo.sh confirm
bash s-vit/fot_transfer/run_full_zo.sh status confirm
```

默认目录为 `$HOME/home/tmp/full-zo-cifar10-v1/{smoke,screen,confirm}`。环境变量 `FULL_ZO_OUT` 可以更改公共父目录。训练中断后在同一命令末尾加 `--resume`，例如 `bash s-vit/fot_transfer/run_full_zo.sh screen --resume`。已完成的组跳过，未完成组从上次验证快照继续。两个验证点之间的进度会重算。数值异常的组标记为 `range_failure` 并继续其他组，调整配置时另开目录。

## 更新规则与对齐范围

全部暴露的模型参数参与更新，含卷积、CLS、位置编码、注意力、MLP、归一化和校准过的分类头。公共初始头的预训练独立于本实验。每次更新用同批输入和标签，在未扰动的参数中心同时构造正负两组权重，使用两次交叉熵计算得到标量，再按同一组方向执行 SGD。无反向传播、动量或权重衰减。训练步内不评估中心模型，验证与固定训练子集前向另计。

| 方法 | 矩阵扰动方向 | 单步系数 | 默认筛选学习率 |
|---|---|---|---|
| MeZO | 逐元素标准高斯 Z | Δ / (2σ) | 3e-7、1e-6、3e-6 |
| LOZO | U Vᵀ，秩 4，阶段内复用高斯 V | Δ / (2σr) | 3e-7、1e-6、3e-6 |
| Subspace-MeZO | P U，P 列正交，秩最多 64 | Δ / (2σ) | 1e-6、3e-6、1e-5 |

其中 Δ 是正扰动和负扰动的批平均交叉熵之差。更新量为负学习率乘系数再乘扰动方向。批大小 4，σ=0.001，第 1 步生成投影并在第 100、200 等步刷新。矩阵按第一维展开，一维向量用标准高斯方向。LOZO 沿用[参考代码](../../ZO-Muon/vit/zo_optimizer.py)的全局 1/r 系数。三个方法共用同一种 SGD 实现，一维参数也遵循指定学习率。投影与每步方向使用独立随机流，同一步两次前向及更新复用已采样张量，避免按张量重置随机种子或在刷新时重采样。这是针对现有明文 ViTLite 的移植。所有精度均以本实验的共同起点为参照。

## 怎样读结果

- `report.json` 中的 `initial_validation` 和各组 `observations[].validation` 是未扰动模型的验证结果。主比较为相同步数和前向预算下的末步 Top-1 及 CE。多种子统计只包含完成全部种子的组合。与旧实验比较时，注意核对种子、batch 和样本预算。
- `initial_training_subset`、`training_subset` 使用每个种子训练顺序的前 256 张图（smoke 为 16 张）。`mean_perturbed_ce` 是训练期间变动批次的正负扰动累计均值，判断模型变化应看固定子集和验证集。
- `parameter_delta_l2` 分别给出骨干、分类头相对初始参数的变化。`checkpoint` 指向该次完整模型快照，`sha256` 用于恢复校验。单个快照约 22 MB。
- `cumulative.max_abs_c`、`cumulative.abs_c_above_8`、`max_abs_lr_c` 记录截至当前步的系数最大绝对值、绝对值超过旧提示方案阈值 8 的次数、学习率乘系数的最大绝对值。这些统计用于三方定点设计，明文运行不据此裁剪。GeLU 范围审计覆盖该组的扰动与评估前向，初始验证另记。三方定点范围和实际通信成本须单独验证。

## LOZO 学习率对照

在 CIFAR-10 上比较五种学习率设置，检查第 4,800 步之后的准确率回落能否缓解。三次重复沿用种子 20261108、20261109、20261110。每个种子固定训练样本顺序和扰动方向。批大小 4，秩 4，扰动尺度 0.001，投影刷新间隔 100。每组训练一个 epoch，共 10,002 步，包含各方末尾的小批次。

| 组 | 初始学习率 | 调度 | 每个种子新增训练前向 |
|---|---:|---|---:|
| A | 1e-6 | 固定，直接读取已完成的对照 | 0 |
| B | 5e-7 | 固定 | 20,004 |
| C | 3e-7 | 固定 | 20,004 |
| D | 1e-6 | 从第 1 步开始余弦衰减 | 20,004 |
| E | 1e-6 | 复用 A 的前 4,800 步，此后余弦衰减 | 10,404 |

保留之前的 `lozo-epoch1-v1/screen/report.json` 和各个种子的 `step-004800.pt`。程序先核对输入哈希、超参数、验证集、初始预测和三个快照的校验和。E 从第 4,801 步继续训练，恢复模型、累计统计和 GeLU 审计，按原始步号重建样本顺序和扰动。原目录只读。新实验合计增加 211,248 次训练批前向，固定训练子集与验证查询另计。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export LOZO_BASELINE="$HOME/home/tmp/lozo-epoch1-v1/screen"
export FULL_ZO_OUT="$HOME/home/tmp/lozo-lr-v1"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-lr
```

中断后，在相同环境和路径下给训练命令追加 `--resume`。已完成的组自动跳过，其他组从最近的验证快照继续。另一个终端可随时查看汇总。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
FULL_ZO_OUT="$HOME/home/tmp/lozo-lr-v1" bash s-vit/fot_transfer/run_full_zo.sh status lozo-lr
```

D、E 的最后一个初始学习率步分别为 `s = 1` 和 `s = 4800`。之后第 t 步的学习率为 `lr * (1 + cos(pi * (t-s)/(10003-s))) / 2`，在最后一次更新后降至零。日志中的 `lr` 是初值，`step_lr` 是当步实际值。`max_abs_lr_c` 统计各步学习率与系数乘积的绝对值最大值。

结果写入 `$FULL_ZO_OUT/lozo-lr/report.json`。先比较第 10,002 步的三种子验证 Top-1、样本标准差、CE 和相对 A 组末步的配对差值。再比较各组与自身第 4,800 步的变化，以及相对 A 组第 4,800 步早停的收益。最高平均 Top-1 在同一验证步跨种子计算，打平时优先选平均 CE 较低、步数较小的记录。训练和汇总均不读取官方测试集。

## LOZO 秩与投影刷新间隔

复用上轮 D 组在第 4,800 步的三条验证记录作为基准。新配置都从相同的初始模型和校准分类头出发。固定 batch size 4、扰动尺度 0.001、初始学习率 1e-6 和 10,002 步余弦调度，在第 4,800 步停止。此时实际学习率约为 5.317e-7。每 1,200 步评估 5,000 张验证图像和 256 张固定训练子集图像。三个种子为 20261108、20261109、20261110。

| 阶段 | 固定项 | 比较设置 | 复用结果 |
|---|---|---|---|
| 1 | 每 100 步刷新 | 秩 1、2、4、8、16 | D 组，秩 4 |
| 2 | 阶段 1 选出的秩 | 间隔 10、50、100、200、500 步 | 阶段 1 的间隔 100 |

每阶段以第 4,800 步的三种子平均验证 Top-1 选择配置。程序用三次验证的正确数之和判定并列，打平时依次优先较低的平均 CE、较小的秩、较大的刷新间隔。第一阶段有任何组缺失或数值失败时，不自动选择秩。所有报告中的查询数均按每步两次训练前向计，验证与固定训练子集前向另计。每阶段新增 12 次训练，两阶段共增加 230,400 次训练前向，保存 96 个新快照，约 2.1 GB。

一次启动即可顺序执行两个阶段。脚本只读取上轮学习率实验的 `report.json`，核对输入哈希、D 组配置、初始验证、样本数和各观测点的学习率。保留原实验目录以便定位 D 组快照。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export LOZO_LR_DIR="$HOME/home/tmp/lozo-lr-v1/lozo-lr"
export FULL_ZO_OUT="$HOME/home/tmp/lozo-sweep-v1"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-sweep
```

另一个终端可随时查看进度和已完成的三种子对照。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
FULL_ZO_OUT="$HOME/home/tmp/lozo-sweep-v1" bash s-vit/fot_transfer/run_full_zo.sh status lozo-sweep
```

中断后在相同环境和路径下给训练命令追加 `--resume`。结果写入 `$FULL_ZO_OUT/lozo-sweep/report.json`，其中 `summary.ranks` 和 `summary.intervals` 含各步均值、样本标准差、逐种子准确率和末步配对差。第二阶段配对差相对选中秩下的间隔 100，两个阶段的“较 D”均相对原来的秩 4、间隔 100。选出的组合是同一验证集上的分阶段筛选结果。全程不读取官方测试集。

沿用 D 组的 LOZO 公式。矩阵方向为未归一化的 U Vᵀ，固定 σ 时矩阵单元素扰动的理论均方根为 σ√r，更新系数包含 1/r。因此秩对照同时反映子空间维数和扰动尺度的影响。报告还记录平均绝对损失差和最大绝对估计系数，便于比较不同秩的数值范围。刷新规则仍为第 1 步及间隔的各个正整数倍。

## LOZO 扰动尺度与批大小

固定上一轮选出的秩 4 和刷新间隔 100。沿用初始学习率 1e-6、10,002 步余弦周期和 4,800 步停止点。每步在同一批图片上做正负两次前向，更新骨干和分类头。每个配置使用种子 20261108、20261109、20261110，按种子配对。只使用 5,000 张验证图片选择配置，全程不读取官方测试集。

1. 固定批大小为 4，比较 σ 为 0.0005、0.001、0.002 的结果。直接复用 `lozo-lr` 中 D 组的 σ=0.001 记录，新增 6 次训练。所有配置的三个种子完成后，按第 4,800 步平均验证 Top-1 选择 σ。
2. 固定选出的 σ，保留第一阶段批大小为 4 的结果，依次增加 8、16、32、64，共新增 12 次训练。各组从相同初始权重开始。分别按相同更新步数和相同样本数选出批大小。所有选择先比较验证正确数之和，再优先平均 CE 较低者，仍并列时优先较小的 σ 或批大小。

| 批大小 | 累计 19,200 张时的步数 | 对应训练查询 | 4,800 步累计训练样本数（含重复） |
|---:|---:|---:|---:|
| 4 | 4,800 | 9,600 | 19,200 |
| 8 | 2,400 | 4,800 | 38,400 |
| 16 | 1,200 | 2,400 | 76,768 |
| 32 | 600 | 1,200 | 153,504 |
| 64 | 300 | 600 | 306,304 |

上表按三方数据量 13,334、13,333、13,333 计算，每轮保留各方末尾不足一批的样本。相同种子下，等样本量评估都使用每方第一轮打乱后的前 6,400 张，批次分组和更新次数随批大小变化。余弦学习率按步数推进，因此各组在此处的学习率也不同。相同步数时每组均为 9,600 次训练查询，每次查询处理的图片数不同。两种比较都不代表等耗时或等通信量。

每 1,200 步评估一次，批大小为 32、64 时分别在第 600、300 步额外评估并保存快照。每个种子的 256 张固定训练子集沿用批大小 4 的选取顺序。新增训练共 172,800 次批前向，评估另计，预计保存 78 个新快照，约 1.7 GB。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export LOZO_LR_DIR="$HOME/home/tmp/lozo-lr-v1/lozo-lr"
export FULL_ZO_OUT="$HOME/home/tmp/lozo-sigma-batch-v1"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-sigma-batch
```

中断后使用相同路径和设置，在训练命令末尾添加 `--resume`。程序校验来源报告和最近一次待恢复的快照，跳过已完成的训练。另一个终端可查看进度。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
FULL_ZO_OUT="$HOME/home/tmp/lozo-sigma-batch-v1" \
  bash s-vit/fot_transfer/run_full_zo.sh status lozo-sigma-batch
```

结果写入 `$FULL_ZO_OUT/lozo-sigma-batch/report.json`。查看 `summary.selected_sigma`、`summary.best_batch_steps` 和 `summary.best_batch_samples`。批大小对照的配对差均相对同一 σ 的批大小 4。每组的 `final` 与 `matched` 分别给出等步数及等样本量结果。表中的 GeLU 越界调用为训练与评估的累计值。此实验使用明文计算，MPC 下的数值范围、运行时间和通信量需要单独验证。

## 扩大 LOZO 扰动范围，再比较训练长度

两个阶段都固定 BS=4、秩 4、投影刷新间隔 100、初始学习率 1e-6，使用种子 20261108、20261109、20261110。每步在同一个小批次上做正负两次前向，用 LOZO 更新骨干和分类头。每 1,200 步保存模型并评估固定训练子集 256 张和完整验证集 5,000 张。两个阶段分开启动，全程不读取官方测试集。

### 1. 比较更大的 σ

上轮 σ=0.002 位于搜索范围上界。取该组原有的三条 4,800 步轨迹作为对照，新增 σ=0.003、0.005、0.008、0.010。每组从原始学生和校准分类头开始，使用 10,002 步余弦周期，在第 4,800 步停止。每个种子处理 19,200 张图片，每次训练查询对应一个批次前向。四个新设置共 12 次训练、115,200 次训练查询、48 个新快照，约 1.05 GB。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export FULL_ZO_OUT="$HOME/home/tmp/lozo-sigma-wide-v1"
export LOZO_SIGMA_BATCH_DIR="$HOME/home/tmp/lozo-sigma-batch-v1/lozo-sigma-batch"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-sigma-wide
```

按 σ 从小到大运行，先跑完同一 σ 的三个种子。按第 4,800 步三个种子的验证正确数之和选择 σ，打平时依次优先平均 CE 更低、σ 更小的配置。结果保存在 `$FULL_ZO_OUT/lozo-sigma-wide/report.json` 的 `summary.selected_sigma`。每个候选的 `summary.groups` 条目含验证曲线、逐种子配对差和数值统计。平均 |Δ| 取各步正负扰动损失差绝对值的平均。最大 |c| 和最大 |lr·c| 分别反映估计系数和乘方向前的更新尺度。|c|>8 的计数沿用旧提示实验的参考阈值，不触发剪裁。GeLU 审计包含训练和评估，实际 MPC 范围仍需另测。

### 2. 使用选中 σ 比较训练长度

保留上轮和本轮的报告及快照。训练脚本核对输入哈希、初始验证、种子、学习率轨迹和接续快照的 SHA-256。每轮步数按三方各自保留尾批计算，合计 10,002 步。每个完整轮末另存一次快照并验证。

| 训练终点 | 余弦周期 | 每个种子累计训练查询 | 起点 |
|---|---:|---:|---|
| 4,800 步 | 10,002 | 9,600 | 复用选中 σ 的短训练结果 |
| 1 轮，10,002 步 | 10,002 | 20,004 | 从选中 σ 的第 4,800 步快照接续 |
| 2 轮，20,004 步 | 20,004 | 40,008 | 原始学生和校准分类头 |
| 3 轮，30,006 步 | 30,006 | 60,012 | 原始学生和校准分类头 |

第 1 轮与短训练共用相同的学习率轨迹。2 轮和 3 轮的学习率周期各自覆盖整个训练，因此重新开始。两者和 1 轮的差异同时包含了训练长度及学习率调度的影响。三个长配置共新增 9 次训练、331,272 次训练查询和 153 个快照，约 3.35 GB。表中查询量计入复用的前缀，全部查询统计均排除评估。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
export FULL_ZO_OUT="$HOME/home/tmp/lozo-sigma-wide-v1"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-length
```

默认从同一输出根目录下的 `lozo-sigma-wide` 读取结果。若分开存放，可用 `LOZO_WIDE_DIR` 指向含 `report.json` 的扰动实验目录。长训练报告位于 `$FULL_ZO_OUT/lozo-length/report.json`。按四个预设终点的平均验证 Top-1 选择，打平时优先平均 CE 较低、步数较少者，写入 `summary.selected_target_step`。中途评估用于观察收敛趋势。

### 查看进度与恢复

在仓库根目录和 `selma-plus` 环境中执行对应的状态命令。

```bash
export FULL_ZO_OUT="$HOME/home/tmp/lozo-sigma-wide-v1"
bash s-vit/fot_transfer/run_full_zo.sh status lozo-sigma-wide
bash s-vit/fot_transfer/run_full_zo.sh status lozo-length
```

同一参数组的种子齐全后显示配对结果，阶段结束后显示选择结果。进程中断时，在原训练命令末尾加 `--resume`，程序会从已保存的最近评估点恢复。若发生数值错误，报告标记 `range_failure` 并列出失败配置，整组从选择中排除，其他配置继续执行。此时先检查错误记录，确认剩余候选可用后再启动下一阶段。

## 测试

```bash
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
python -m unittest -v fot_transfer.test_full_zo
```
