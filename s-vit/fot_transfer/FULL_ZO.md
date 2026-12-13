# CIFAR-10 明文全参数零阶微调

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

## 测试

```bash
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
python -m unittest -v fot_transfer.test_full_zo
```
