# ViT-B/16 异构注意力蒸馏与三方前向检查

## 目标与数据

第一阶段把 [Google ImageNet-21K ViT-B/16](../fot_transfer/VIT21K.md) 转成固定头路径的 CIFAR-10 学生。输入为 224×224，含 196 个图像 token 和 1 个 CLS，共 12 层，每层 12 头，每头 64 维。保留 Google 的 pre-LN 残差。旧 ViT-Lite 继续使用原来的 FFN 残差接法。

教师使用原始 Softmax、GeLU 和公开数据上训练的 Adam 分类头。沿用同一份划分和双线性缩放，像素归一化到 [-1,1]。学生只用 5,000 张公开训练图，另用 5,000 张验证图选模型。40,000 张模拟私有图不参与校准、训练或验证，官方测试图不解码。公开数据蒸馏使用反向传播。后续私有零阶更新需要另做实验，报告其相对于**蒸馏完成的学生**的增量。当前学生面向 CIFAR-10，迁移到其他任务要单独说明公开数据来源和分类头设置。

## 服务器复现

在已备有 CIFAR-10 归档和原始划分的 selma-plus 环境中执行。缺少教师依赖时可执行 `python -m pip install ml-collections scipy`。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_vit21k.sh train
```

- 默认读取 `~/home/datasets/cifar-10-python.tar.gz`、`~/home/tmp/cifar10-transfer-splits-v1.json`、`~/home/models/ViT-B_16.npz` 和 `~/home/tmp/vit21k-cifar10-v1/probe/head.pt`。检查归档、划分、类别、预处理和权重指纹。若默认分类头不存在，自动执行 `fot_transfer/run_vit21k.sh probe`，该阶段可下载校验 Google NPZ。CLIP 的 `ViT-B-16.pt` 不适用。
- 可通过 `VIT21K_BASE`、`VIT21K_SPLITS`、`VIT21K_CHECKPOINT`、`VIT21K_HEAD`、`VIT21K_DEVICE`（cpu 或 cuda）覆盖位置或设备。教师探测的输出根目录由 `VIT21K_OUT` 指定。
- `HATTN_B16_OUT` 默认是 `~/home/tmp/hattn-b16-cifar10-v1`。每个阶段独立建目录，已有目录不会被覆盖。正式结果在 `train/report.json` 和 `train/best.pt`。如需重跑，选择新的输出根目录。
- 快速验证可把 `train` 换成 `smoke`，使用 320 张公开训练图、100 张验证图、batch size 8、2 轮。正式训练从同一个原始教师重新开始。可在 `train` 或 `smoke` 之后指定 `--rsa-cap`、`--lr`、`--epochs`、`--batch-size` 等。
- 在同一环境的另一终端中执行 `bash s-vit/hattention/run_vit21k.sh status` 或 `bash s-vit/hattention/run_vit21k.sh status smoke` 查看已完成的轮次。训练终端另有 batch 进度。

## 转换和蒸馏

1. 默认取 128 张按类别交错的公开图，在原教师每层的相同输入上比较 RSA、LSA、Mixer 对 Softmax 头输出的近似。每头拟合一个缩放系数与逐通道偏置。误差按全 token 均值的 75% 加 CLS 的 25% 计算，每层最多 6 个 RSA 头，选择相对 LSA 或 Mixer 误差下降最多的头。RSA 校准分母过小的头不入选。记录 144 个头的固定路径。这个上限是初始实验设置，没有使用旧 257-token 模型的耗时表，也未声称为实测最优结构。
2. 按公开统计缩放 Q/K/V、MLP 隐层和各残差支路，相关系数折入权重和偏置。在每个 MLP 通道上拟合缩放后 G2 到 GeLU 的仿射近似。激活、注意力和有效 LayerNorm epsilon 都可能变化，转换后重新测初始学生。残差缩放也改变了后续 patch 提示的相对幅度，迁移旧提示或扰动时需重新校准。
3. 默认对全部学生参数使用 AdamW，权重衰减为 0，初始学习率 2e-5，余弦衰减，10 轮，每批 16 张。残差支路的学习率与梯度按折入的尺度调整。损失包含监督交叉熵、温度 2 的教师到学生 KL 乘温度平方、最终 CLS 均方误差以及 GeLU 输入逼近边界时的惩罚。教师冻结，训练期间缓存公开图的教师目标。训练与验证均不做随机图像增强。
4. 每轮记录训练损失分项、验证 CE、Top-1 和越界位置。优先选验证集无越界的轮次，再比较 Top-1，平局取 CE 较小者。重新加载选中权重，对全部公开训练和验证样本复核输入范围，并另做将图像和权重舍入至 Q17 的明文复核。Q17 复核中间计算仍是浮点。全量无越界标为 `plaintext_checked`，子集为 `smoke_only`。若选中模型越界，保留诊断文件并以 `range_failure` 退出。报告中的 `audit` 按位置保存最小值和最大值。
5. 可用 `hattention.vit21k.load_student` 读取 `best.pt` 的结构和参数，并用 `training.model.forward` 复用明文或三方算子。原 ViT-Lite 的 `--fixed-student` 入口有不同的模型格式和图像尺寸。

## 三方检查

明文结果满足实验目标后，按顺序运行。三方各用一张可见 CUDA 卡，仅测试一张固定公开图和零提示。单独测试试跑模型的首块可用 `block smoke`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_vit21k.sh block
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_vit21k.sh mpc
```

- `block` 在 P0 对比首块 197×768 的输出，记录最大、平均绝对误差和相对 L2 误差。`mpc` 要求正式学生通过明文检查，核对报告、划分和权重指纹后对比 12 层输出的 logits 和 Top-1。检查目录为 `block-train` 与 `mpc-train`，结果为 `comparison.json`。先检查误差大小，再决定是否扩大样本。
- P0 读取权重和公开输入，舍入到最近的 Q17 格点后秘密分享，使用现有 SecretOps、carry-save 截断和数值失败位检查。对照输出只在 P0 重构。三方运行耗时包含材料准备和范围检查，无法直接拿来填在线微调时间表。单样本对照无法验证全量准确率或提供安全性证明。
- 实验记录的范围包括残差绝对值不超过 64、LayerNorm 仿射参数不超过 4、Q/K/V 不超过 16、RSA 分数小于 16、分母在 [0.0005, 2048]、GeLU 输入不超过 12、logits 不超过 64。未来私有输入和扰动需在实际执行时另验。

## 首次 CPU 试跑

使用默认 smoke 的 320 张训练图和 100 张验证图。128 张校准图选出 72 个 RSA、42 个 LSA、30 个 Mixer。教师在该验证子集为 95%，转换后的学生为 27%，蒸馏第 1 和 2 轮为 41% 和 55%。第 2 轮验证 CE 为 1.276569，仅对输入和权重舍入到 Q17 后为 1.276812，Top-1 均为 55%。公开训练和验证子集均未观测到越界。

本地 CPU 三方对一张公开图执行了真实学生的首块，范围检查通过，平均绝对误差约 7.45e-5，最大绝对误差约 0.00260，相对 L2 误差约 0.774%。上述记录仅用于验证流程。正式蒸馏、完整三方推理、私有微调和测试集评估仍需分别验证。
