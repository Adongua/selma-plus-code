# 异构注意力 ViT-B/16 的 CIFAR-10 明文迁移

这组实验测量 ImageNet 特征蒸馏后的迁移能力，以及在公开分类头上继续做两次前向的 LOZO 能带来多少增益。全程不启动通信进程，不需要 ImageNet 图片、教师模型或三方环境。

## 运行

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export HATTN_IN_OUT="$HOME/home/tmp/hattn-b16-imagenet-subset-36-v1"
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar.sh smoke &&
bash s-vit/fot_transfer/run_g2_cifar.sh all
```

在同一项目目录和环境中查看进度。只要正式实验已写入分类头结果，汇总就只显示正式实验。

```bash
bash s-vit/fot_transfer/run_g2_cifar.sh status
```

输入为 `$HATTN_IN_OUT/train-feature/{best.pt,distill.json}`。如果原始审计报告存在，还会核对选中轮次和权重摘要。脚本重新在内存中执行与 `feature-g2` 相同的确定性转换，保留逐层头路径和 pre-LN 结构，调整第 1 和第 12 层的 G2 与前后线性层。不会写回 ImageNet 权重。CIFAR-10 使用新的 768→10 分类头。

默认使用 `~/home/datasets/cifar-10-python.tar.gz` 与 `~/home/tmp/cifar10-transfer-splits-v1.json`，核对原始划分和类别顺序。双线性缩放到 224×224，归一化到 [-1,1]。仅解码训练集，划分为 5,000 张公开图、5,000 张验证图和 40,000 张后续训练图。所有准确率均为验证结果。验证集也用于选择分类头和微调步数，官方测试集保持封存。

## 如何比较

`smoke` 只用各 40 张公开图和验证图，训练 Adam 头 2 轮、零阶头 10 步、全模型 2 步，单独存入 smoke 子目录。正式实验 `all` 依次执行以下三段，也可单独执行。

| 阶段 | 初始化与训练 | 关注指标 |
|---|---|---|
| probe | FP32 冻结骨干，使用公开 CLS 特征训练 Adam 头，20 轮，按验证 CE 最低选取 | 与[标准 ViT-B/16](VIT21K.md) 的 96.58% 比较 |
| head | 同一份公开特征，分类头从零开始，每种子 20,000 步，BS 64，三个种子 | 与标准骨干的 94.63% ± 0.10% 比较。每步只计算两次线性头 |
| full | 从 probe 的 Adam 头出发，用剩余训练图更新全部骨干和头。默认单种子 20261108，400 步，BS 4 | 看相对本次 initial 的 gain_pp、CE、两部分参数的位移。每步两次完整前向 |

全模型实验默认使用固定学习率 1e-7、扰动尺度 1e-4、秩 4、刷新间隔 100。为适配学生参数的量级，残差支路方向按蒸馏时的 residual_scale 缩放，两个 G2 层的方向也应用对应的线性层缩放。正负扰动共享同一批图和方向，更新使用同一缩放后的方向。这是带尺度修正的 LOZO 试跑配置。默认消费 1,600 张训练图，800 次训练查询，另在第 200、400 步各测 5,000 张验证图。验证沿用双精度线性头评估，训练使用 FP32。只有公开 Adam 分类头使用反向传播。

## 输出

默认根目录为 `~/home/tmp/hattn-b16-feature-g2-cifar10-v1`，可用 `G2_CIFAR_OUT` 指定新目录。`probe.json`、`head.json` 和 `full-*/report.json` 分开记录。若已有匹配的完整结果则复用。全模型用验证 Top-1 优先、CE 次优选取，包含第 0 步。选中 0 代表保留原学生和 `probe.pt` 中的分类头，只有微调后胜出的模型才写为 `full-*/best.pt`。范围异常记录在报告中，不对明文激活裁剪，不能据此认定满足 MPC 要求。

单独执行 `full` 时可用 `--seed`、`--steps`、`--eval-every`、`--lr`、`--sigma` 调整实验，均从相同的公开头重新开始。显存紧张时可用 `--eval-batch 4` 降低特征提取和验证的批量。中断的全模型实验不自动覆盖。
