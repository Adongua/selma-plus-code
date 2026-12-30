# ViT-B/16 的 CIFAR-10 和 CIFAR-100 明文迁移

实验使用原始 ViT-B/16 和 ImageNet 特征蒸馏后的 G2 骨干。全程不启动通信进程，不需要 ImageNet 图片或三方环境。

## CIFAR-100 原始 ViT-B/16 全参数 MeZO 批量对照

本组用 [ZO-Muon 的表 1、图 7 和附录 H](https://arxiv.org/pdf/2602.17155) 中的 MeZO 作为参照。A、B、C 对比批大小，C、D 对比学习率。四组使用同一种子 20261107。可选的 `ref4` 在原始模型上复核小批量表现，默认不启动。旧的 G2 BS=4 实验同时改变了模型、初始分类头、增强和扰动尺度，不能直接充当这个对照。

| 组别 | BS | 全模型学习率 | 第 5,000 步累计样本 | 第 20,000 步累计样本 |
| --- | ---: | ---: | ---: | ---: |
| A | 64 | 1e-5 | 320,000 | 1,280,000 |
| B | 128 | 1e-5 | 640,000 | 2,560,000 |
| C | 256 | 1e-5 | 1,280,000 | 5,120,000 |
| D | 256 | 1e-4 | 1,280,000 | 5,120,000 |
| ref4（可选） | 4 | 1e-5 | 20,000 | 80,000 |

加载 Google ImageNet-21K 的 `ViT-B_16.npz`，100 类分类头权重和偏置全零。训练使用 FP32、标准 Softmax 注意力、GeLU 和 LayerNorm，关闭 dropout。每步采样一个全模型高斯方向，在同一批增强图像上执行两次前向，以同一方向和双边差分系数更新全部参数。固定 σ=0.001，不启用反向传播、动量、权重衰减或 G2 尺度修正。训练随机裁剪面积占比为 0.05 至 1，宽高比为 3/4 至 4/3，双线性缩放至 224。验证直接双线性缩放至 224。RGB 各通道均值和标准差均为 0.5。

保留本项目 40,000 张训练图和 5,000 张验证图。每步按顺序轮换一个训练分片，分片内随机打乱，尾批不足时从该分片下一次洗牌补齐。相同分片的同一抽样位置跨组复用裁剪随机种子。5,000 张公开图和官方测试集不参与本次对照。由于数据划分和采样方式有差异，结果应标明内部验证集，不能直接当作论文测试集复现值。

在服务器仓库根目录运行。GPU 数量不足时队列自动接续，默认只用 GPU 0。

```bash
# 可选的两步自检，GPU 使用各组实际批大小，CPU 缩至 2，验证均用 100 张
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_cifar100_mezo.sh smoke C
# 四组同时跑到第 5,000 步
CUDA_VISIBLE_DEVICES=0,1,2,3 bash s-vit/fot_transfer/run_cifar100_mezo.sh pilot
bash s-vit/fot_transfer/run_cifar100_mezo.sh status
# 如只需续跑 C 和 D 至第 20,000 步，省略组名则运行全部四组
CUDA_VISIBLE_DEVICES=0,1 bash s-vit/fot_transfer/run_cifar100_mezo.sh run C D
# 可单独测量同条件下的 BS=4
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_cifar100_mezo.sh pilot ref4
bash s-vit/fot_transfer/run_cifar100_mezo.sh status ref4
```

默认输出为 `~/home/tmp/vitb16-cifar100-mezo-v1/`，可用 `CIFAR100_MEZO_OUT` 更改。正式目录 `train/<组别>/` 保存 `report.json` 和最近一次验证的权重，短测单独写入 `smoke/`。每 100 步写入进度，每 1,000 步和额外对照点验证并保存，可用同一命令恢复。日志位于 `logs/<组别>-<模式>.log`。

同一步数对应相同的训练批前向次数，单张图像的前向总次数则为累计样本数的两倍，均排除验证。另可按相同样本数比较，A/B/C 分别在 5,000/2,500/1,250 步达到 32 万张次，在 20,000/10,000/5,000 步达到 128 万张次。报告以指定步数的验证 Top-1 和 CE 为准。

## CIFAR-100 G2 ViT-B/16 大批量 MeZO

四组均使用 ImageNet 特征蒸馏学生的 G2 转换结果。100 类分类头的权重和偏置从零开始，同其余可训练参数一起用 MeZO 更新。每步在同一批 256 张增强图像上用同一高斯方向做正负两次前向，σ 固定为 0.001，分类头与其余可训练参数共用学习率。全程关闭自动微分，无一阶更新。

| 组别 | 方法 | 学习率 | 分类头以外更新的参数 | 原始 ViT 对照组 |
| --- | --- | ---: | --- | --- |
| A | ZO-SFT | 1e-5 | 整个 G2 骨干 | C |
| B | ZO-SFT | 1e-4 | 整个 G2 骨干 | D |
| C | ZO-PT | 1e-4 | 3 个浅层提示 token | — |
| D | ZO-LoRA | 1e-4 | 各层 Q、V 的低秩矩阵，秩和 α 均为 4 | — |

ZO-SFT 沿用 G2 的残差和前馈层尺度修正。ZO-PT 在缩放前的坐标中以标准差 0.05 初始化提示。ZO-LoRA 随机初始化 A 矩阵，B 矩阵初始为零。数据划分、样本顺序、随机裁剪、验证节点和计数方式与上一节共用。每个种子跑满 20,000 步共处理 512 万训练样本次，执行 40,000 次训练批前向。旧 BS=4 五轮结果只处理 20 万样本次，初始化和增强也有差异，不能将精度差异单独归因于批大小。

在服务器仓库根目录执行。默认使用 GPU 0，指定多张卡时按组分配，卡数不足时依次排队。

```bash
# 两步自检，GPU 使用 BS=256，CPU 使用 BS=2，均取 100 张验证图
CUDA_VISIBLE_DEVICES=0,1,2,3 bash s-vit/fot_transfer/run_g2_cifar100_mezo.sh smoke
# 首个种子 20261107，先跑至 5,000 步
CUDA_VISIBLE_DEVICES=0,1,2,3 bash s-vit/fot_transfer/run_g2_cifar100_mezo.sh pilot
bash s-vit/fot_transfer/run_g2_cifar100_mezo.sh status
# 从最近的检查点继续至 20,000 步
CUDA_VISIBLE_DEVICES=0,1,2,3 bash s-vit/fot_transfer/run_g2_cifar100_mezo.sh run
# 示例，若选中 A、C、D，补齐三个种子。confirm 需要显式给出组名
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/fot_transfer/run_g2_cifar100_mezo.sh confirm A C D
```

`confirm` 保留首个种子的结果，补跑 20261108、20261109，缺少的步数也会补齐。各组分别统计 5,000 张验证图上的 Top-1 均值和样本标准差。检查 `status` 中的种子数、已保存步数和验证越界记录。初始越界也会单独列出，便于区分训练前后的变化。明文验证越界不代表训练程序中断。

默认从 `$HATTN_IN_OUT/train-feature/` 读取学生模型，未设置时使用 `~/home/tmp/hattn-b16-imagenet-subset-36-v1/train-feature/`。输出默认在 `~/home/tmp/g2-vitb16-cifar100-mezo-v1/`，可用 `G2_CIFAR100_MEZO_OUT` 修改。日志位于 `logs/<组别>-<模式>.log`。自检存入 `smoke/`，`status` 只读取 `train/<组别>/report.json`。每 100 步写入进度，每 1,000 步和额外验证节点保存检查点。中断后重用同一命令即可。

## CIFAR-100 六组微调

复用 LP 的 CIFAR-100 细标签划分，重新随机初始化 100 类分类头。每轮使用三方合计 40,000 张训练图，BS=4，各方保留尾批，共 10,002 步。验证集 5,000 张，另外 5,000 张公开图不参与训练，官方测试集保持关闭。已有的 LP 结果单独保留。

| 方法 | 骨干 | 优化器 | 骨干或适配参数学习率 | 分类头学习率 | σ |
| --- | --- | --- | ---: | ---: | ---: |
| SFT | 原始 | AdamW | 1e-5 | 1e-3 | — |
| PT | 原始 | AdamW | 1e-3 | 1e-3 | — |
| LoRA | 原始 | AdamW | 1e-4 | 1e-3 | — |
| ZO-SFT | G2 | MeZO | 1e-5 | 1e-5 | 1e-4 |
| ZO-PT | G2 | MeZO | 1e-4 | 1e-4 | 1e-3 |
| ZO-LoRA | G2 | MeZO | 1e-4 | 1e-4 | 1e-3 |

沿用 CIFAR-10 的超参数。PT 使用 3 个浅层提示，LoRA 作用于各层 Q、V，r=α=4。两种方法均联合更新分类头。原始骨干读取 `~/home/models/ViT-B_16.npz`，AdamW 权重衰减为 0.01。G2 读取特征蒸馏目录 `$HATTN_IN_OUT/train-feature`，每步使用一次双边差分。跨骨干比较同时包含模型结构和优化方法的影响。

在服务器仓库根目录激活 `selma-plus` 后，按可用 GPU 调整编号。每张卡一次执行一组，完成后接下一组。默认只使用 GPU 0。

```bash
# 三个基线各跑三个种子五轮，三个零阶方案各跑首个种子一轮
CUDA_VISIBLE_DEVICES=0,1,2,3 bash s-vit/fot_transfer/run_cifar100_six.sh pilot
# 另一终端查看六组正式报告
bash s-vit/fot_transfer/run_cifar100_six.sh status
# 检查零阶验证结果后，只续跑三个零阶方案至完整预算
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/fot_transfer/run_cifar100_six.sh zo-full
```

也可直接选择 `run` 一次跑满六组。正式预算为每组 20261107、20261108、20261109 三个种子，每种子 5 轮，取第 50,010 步的验证 Top-1 和 CE。零阶预实验显示 `pilot_only`，续跑复用第 10,002 步检查点。中断后重跑同一命令可恢复至最近保存的验证点，已完成的组跳过训练。单独使用 `smoke` 可为每组测试两步，不写正式报告。

默认输出目录为 `~/home/tmp/vitb16-cifar100-six-v1/`，基线保存在其 `original-vit-b16/` 子目录，日志位于 `logs/<方法>-<模式>.log`。启动终端每分钟显示各运行任务的最新一行。若更换配置，请用 `CIFAR100_SIX_OUT` 指定新目录。G2 的验证越界记录用于检查数值范围，历史 LP 实验曾出现 `b11.gelu_input` 越界，应与明文准确率分开报告。

## CIFAR-10 原始 ViT-B/16 三组基线与 G2 ZO-SFT

在服务器仓库根目录激活 `selma-plus` 环境后执行。以下示例使用三张卡，避开 GPU 1。若四张卡均可用，改用 `CUDA_VISIBLE_DEVICES=0,1,2,3` 可同时启动四组。未设置时仅使用 GPU 0，逐组执行。

```bash
CUDA_VISIBLE_DEVICES=0,2,3 bash s-vit/fot_transfer/run_cifar10_four.sh run
# 在另一终端查看四组正式进度
bash s-vit/fot_transfer/run_cifar10_four.sh status
```

| 顺序 | 方法 | 模型与更新范围 | 优化器 | 骨干或适配参数学习率 | 分类头学习率 |
| --- | --- | --- | --- | ---: | ---: |
| 1 | ZO-SFT | 特征蒸馏后的 G2，全参数 | MeZO，σ=1e-4 | 1e-5 | 1e-5 |
| 2 | SFT | 原始 ViT-B/16，全参数 | AdamW | 1e-5 | 1e-3 |
| 3 | PT | 原始 ViT-B/16，3 个浅层提示 token 和分类头 | AdamW | 1e-3 | 1e-3 |
| 4 | LoRA | 原始 ViT-B/16，各层 Q、V 的低秩矩阵和分类头，r=α=4 | AdamW | 1e-4 | 1e-3 |

三组基线读取 Google ImageNet-21K 权重 `~/home/models/ViT-B_16.npz` 并校验 SHA-256。使用标准 Softmax、GeLU 和 LayerNorm，关闭 dropout，AdamW 权重衰减为 0.01。原始模型不做 G2 的算子范围检查。旧入口 `run_g2_cifar.sh sft`、`pt` 和 `lora-adamw` 仍使用 G2，旧结果仅作同骨干对照。跨骨干比较反映了模型与微调方法的共同影响。

四组均按种子 20261107、20261108、20261109 顺序独立运行。共用相同的随机分类头初始化规则、训练顺序和图像预处理。每个种子训练 5 轮，BS=4，每轮 40,000 张、10,002 步，报告第 50,010 步在 5,000 张验证图上的 Top-1 和 CE。官方测试集保持关闭。

每张指定的卡一次运行一组，空闲后领取下一组。某组失败时其余组继续，最终返回非零状态。使用 `smoke` 代替 `run` 可单独检查每组两步训练。正式运行中断后重跑同一命令会从各自已保存的验证点恢复，已完成的组会跳过训练。

- 三组基线在 `~/home/tmp/vitb16-cifar10-four-v1/original-vit-b16/` 下分别保存。四组日志在同级的 `logs/` 下，根目录可用 `CIFAR10_FOUR_OUT` 指定。
- ZO-SFT 默认沿用 `~/home/tmp/g2-mezo-cifar10-lr1e-5-v1/mezo-full-v1/` 的同配置预实验，配置不匹配时停止该组。两轮分组诊断的检查点不参与续跑。可用 `CIFAR10_ZO_OUT` 指定另一输出根目录。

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

## 随机分类头与骨干联合更新的 MeZO 实验

这组明文实验与 `exact-adam` 采用相同的 G2 骨干、随机分类头初始化、训练划分和批次顺序。分类头权重从标准差为 0.001 的零均值高斯分布采样，偏置初始化为零。整个实验不加载 `probe.pt`，不使用公开图训练分类头，也不复用骨干特征。

每步在残差校准和 G2 缩放前的参数坐标下采样一个全维高斯方向，将方向映射到 G2 模型，并在同一批图上执行正负两次完整前向。用两个平均交叉熵之差除以两倍扰动尺度，沿同一方向对骨干和分类头执行一次 SGD 更新。实现保留扰动张量，适合比较准确率，不能用于评估原地重建扰动的显存收益。默认学习率 `1e-7` 和扰动尺度 `1e-4` 沿用旧全参数短实验的起始值，尚未针对随机头校准。

先在服务器上运行单种子试验。种子为 20261107，BS 为 4，在第 0、400、1,200 步对 5,000 张验证图重新计算特征，观察 Top-1、交叉熵、骨干及分类头各自的参数位移和越界记录。训练查询只计入正负扰动前向。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh mezo --pilot
bash s-vit/fot_transfer/run_g2_cifar.sh mezo-status
```

试跑结束显示 `pilot_only`。如决定维持原配置，去掉 `--pilot` 继续首个种子，并依次运行 20261108、20261109。正式实验固定每种子 5 轮，每轮 10,002 步，报告末轮三种子均值与样本标准差。第 4,800 步和每轮末另做验证。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh mezo
```

每个种子保留最近一次验证后的模型，报告和检查点在 `$G2_CIFAR_OUT/mezo-full-v1/` 下。中断后重复原命令即可从最近的检查点继续。更改 `--lr` 或 `--sigma` 时请另设 `G2_CIFAR_OUT`。两步自检命令 `mezo-smoke` 仅用 40 张验证图，结果单独写到 `mezo-smoke-v1/`。

## 全参数 MeZO 分组学习率诊断

以 ViT-B/16 G2 和 CIFAR-10 检查第二轮准确率是否再次下降。固定种子 20261107、BS 4、扰动尺度 1e-4，共 20,004 步。各组使用相同的初始权重、数据顺序和逐步随机方向。每步仍用同一批图做两次全模型扰动前向，计算一个差分系数。只在更新时对骨干和分类头分别乘以学习率，分类头包含权重和偏置。

| 组 | 骨干学习率 | 分类头学习率 | 对照目的 |
| --- | ---: | ---: | --- |
| A | 3e-5 | 3e-5 | 只读旧实验同一种子的前两轮 |
| B | 1e-5 | 1e-5 | 同时调低两个学习率 |
| C | 1e-6 | 3e-5 | 相对 A 只降低骨干学习率 |
| D | 1e-7 | 3e-5 | 相对 C 再降低骨干学习率 |
| E | 1e-6 | 1e-4 | 相对 C 只提高分类头学习率 |

在项目根目录执行。自检默认仅使用 40 张验证图，以下命令只自检 C 组。正式命令默认按 B、C、D、E 顺序运行。各组从头开始，分别保存检查点，中断后重复同一条命令会跳过已完成组并从最近的验证点继续。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh mezo-group-smoke --arms C
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh mezo-group
bash s-vit/fot_transfer/run_g2_cifar.sh mezo-group-status
bash s-vit/fot_transfer/run_g2_cifar.sh mezo-group-status --arms C --details
```

分卡运行时可在两个终端分别给正式命令加 `--arms B C` 和 `--arms D E`，各用独立的可用 GPU。同一组同时只能启动一个进程。正式输出为 `$G2_CIFAR_OUT/mezo-group-v1/<组名>/`，自检输出为 `mezo-group-smoke-v1/`。状态命令默认读取 `~/home/tmp/g2-mezo-cifar10-lr3e-5-v1/mezo-full-v1/report.json` 作为 A，可用 `G2_MEZO_REFERENCE` 指定报告路径。未找到或配置不一致时跳过 A，不会重跑或改写旧实验。

每组共处理 80,000 个训练样本，训练前向 40,008 次。每 1,000 步在 5,000 张验证图上评估，另保留初始、400、1,200、4,800 步和每轮末的评估。验证不计入训练查询。比较各组第 10,002 和 20,004 步的 Top-1、CE、越界和参数位移。单种子诊断用于选择待复核的配置，不作为五轮三种子正式结果。

`report.json` 中的相对位移为各组参数相对自身初始值的净位移 L2 除以初始 L2。差分系数的均值、绝对值均值、最大绝对值与均方根按相邻验证点之间的更新统计，`count` 给出区间步数。第 10,002 和 20,004 步对应区间仅有 2 和 4 步，解读时应结合相邻长区间。`--details` 显示全部验证节点和各层 RSA 分母、GeLU 输入的最小值与最大值。首次记录越界只代表首次观测到异常的验证点。旧 A 组没有新增的逐层范围与系数统计。

## 补齐一阶 AdamW 与零阶提示微调

以下四组采用相同的 G2 ViT-B/16、随机分类头、BS 4 和数据顺序，与全参数 MeZO 使用独立的输出目录。原 `lora` 命令仍使用 Adam。新命令 `lora-adamw` 另存结果，保留原 Q/V 低秩结构、秩 4 和 α=4。

| 命令 | 更新参数 | 优化器 | 分类头以外的学习率 | 分类头学习率 |
| --- | --- | --- | ---: | ---: |
| `sft` | 全模型 85,806,346 个 | AdamW | 1e-5 | 1e-3 |
| `lora-adamw` | Q/V 低秩矩阵和分类头 155,146 个 | AdamW | 1e-4 | 1e-3 |
| `pt` | 3 个浅层提示和分类头 9,994 个 | AdamW | 1e-3 | 1e-3 |
| `mezo-pt` | 3 个浅层提示和分类头 9,994 个 | MeZO | 1e-4 | 1e-4 |

表中为初始实验配置。AdamW 两组参数均使用 0.01 的权重衰减，可用 `--weight-decay` 修改。两种 PT 的提示均在加入位置编码后插入 CLS 与图像块之间。提示在残差校准前的坐标下以标准差 0.05 的高斯分布初始化，前向时乘以骨干的残差缩放系数。报告中提示位移使用缩放前的坐标。PT 的梯度经过冻结骨干，MeZO-PT 在分类头和提示的联合空间采样一个高斯方向，同批执行两次完整前向，扰动尺度默认 1e-3。所有方法均以平均交叉熵训练。

先在分配到的 GPU 上顺序进行单种子 1,200 步试验。下面以 GPU 1 为例。若要在两张卡上并行，可将方法列表拆成两组，分别指定设备。每个方法仅运行一个实例。

```bash
for method in sft mezo-pt pt lora-adamw; do
    CUDA_VISIBLE_DEVICES=1 bash s-vit/fot_transfer/run_g2_cifar.sh "$method" --pilot || break
done
```

在另一终端使用相同的输出根目录查看状态。

```bash
for method in sft mezo-pt pt lora-adamw; do
    bash s-vit/fot_transfer/run_g2_cifar.sh "$method-status"
done
```

去掉 `--pilot` 可接续运行 3 个种子各 5 轮，每种子 50,010 步。正式输出在 `$G2_CIFAR_OUT/<命令>-v1/`。每个种子仅保留最近一次验证后的检查点。SFT 包含完整模型和 AdamW 状态，每份约 1 GB，需预留写入临时文件的空间。独立两步自检使用命令后缀 `-smoke`，例如 `sft-smoke`。修改学习率或其他配置时请使用新的输出根目录。

## 一阶 LoRA 对照

在 12 个 Transformer 块的 Q、V 投影上分别增加低秩分支，输出增量为 `(alpha/rank) * B(Ax)`。设输入维度为 D，A 的元素在 `[-1/√D, 1/√D]` 上均匀采样，B 从零开始。冻结原始骨干和 K 投影，反向传播更新 LoRA 和随机初始化的分类头。默认秩和 alpha 均为 4，LoRA 有 147,456 个参数，分类头有 7,690 个参数。两组参数使用 Adam，学习率分别为 1e-4 和 1e-3。损失为平均交叉熵。

输入和数据划分与上面的 MeZO 实验相同。两组使用相同的随机头初始化、种子、每方样本顺序、BS 4 和验证节点。每次更新执行一次训练前向和一次反向。正式实验对 20261107、20261108、20261109 各运行 5 轮，每轮 10,002 步。用第 5 轮的验证 Top-1 均值和样本标准差做比较。

在新终端查看设备负载并选定可用 GPU，下面以 GPU 2 为例。在同一终端运行自检和训练。

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=2
bash s-vit/fot_transfer/run_g2_cifar.sh lora-smoke
```

自检使用首个种子的两个训练批次和 40 张验证图，每次从头运行，报告写入 `lora-smoke-v1/`。在 CUDA 上报告 PyTorch 的峰值已分配和峰值保留显存（MiB），涵盖训练和验证。自检的峰值只反映本次短运行。检查 `smoke_only`、非零 B 范数和验证越界记录后，可运行正式实验。

```bash
bash s-vit/fot_transfer/run_g2_cifar.sh lora
bash s-vit/fot_transfer/run_g2_cifar.sh lora-status
```

如只想先跑首个种子 1,200 步，可在训练命令末尾加 `--pilot`。去掉该选项即可续跑。运行中可在另一个终端查询 `lora-status`。正式结果位于输出根目录的 `lora-v1/`，与 MeZO 目录独立。每个种子保留最近一次验证后的低秩矩阵、分类头及 Adam 状态。中断后用原命令恢复，需保留原始骨干和划分文件。更改 `--rank`、`--alpha`、`--lr`、`--head-lr` 或 `--eval-batch` 时请换用新的 `G2_CIFAR_OUT`。

## 零阶 LoRA（MeZO-LoRA）

沿用一阶 LoRA 的 Q/V 分支、初始化、分类头、样本顺序和验证节点。默认秩与 alpha 均为 4，联合更新 155,146 个参数。每步为所有 A、B 矩阵和分类头权重、偏置采样一个联合高斯方向 z，在同一批图上分别用正负扰动做两次完整前向。按 `c = (CE+ - CE-) / (2 * sigma)` 计算差分系数，按 `θ ← θ - lr * c * z` 更新。全程关闭自动求导，原始骨干权重冻结，每次重新计算图像特征。

默认 `--lr 1e-4 --sigma 1e-3` 沿用 CIFAR-10 单头 FOZO 的起始设置。`--head-lr` 缺省时跟随 `--lr`。一阶对照使用 Adam，零阶使用 SGD，比较结果同时受梯度估计方式和优化器影响。每种子正式运行 50,010 步，共 100,020 次训练批前向，查询数不含验证。

在另一个终端选择可用设备，以下以 GPU 3 为例。先运行两步自检，再用首个种子运行 1,200 步。两步自检独立写入 `mezo-lora-smoke-v1/`。

```bash
CUDA_VISIBLE_DEVICES=3 bash s-vit/fot_transfer/run_g2_cifar.sh mezo-lora-smoke
CUDA_VISIBLE_DEVICES=3 bash s-vit/fot_transfer/run_g2_cifar.sh mezo-lora --pilot
bash s-vit/fot_transfer/run_g2_cifar.sh mezo-lora-status
```

状态中可查看训练查询数、Top-1、CE、LoRA 的 B 矩阵范数、分类头净位移和验证越界记录。CUDA 上还会报告 PyTorch 分配和保留的显存峰值。试跑与正式训练共用 `$G2_CIFAR_OUT/mezo-lora-v1/` 下的报告和检查点。沿用同一配置时，去掉 `--pilot` 即可从首个种子的检查点继续并依次跑完三个种子。

```bash
CUDA_VISIBLE_DEVICES=3 bash s-vit/fot_transfer/run_g2_cifar.sh mezo-lora
```

检查点只保存可训练张量、配置和验证记录。方向由种子和步数确定。中断后重复相同命令可恢复到最近一次验证，需保留原始骨干和数据划分。更换学习率、扰动尺度或其他配置时请使用新的 `G2_CIFAR_OUT`，查询状态时也要指定相同目录。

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

## 原版 FoT 的配对实验

已完成 `probe` 后，在相同环境、相同 `HATTN_IN_OUT` 和 `G2_CIFAR_OUT` 下执行。该入口独立于 `all`，不会重训或覆盖已有分类头。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh fot-smoke &&
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar.sh fot
```

另一个终端可执行 `bash s-vit/fot_transfer/run_g2_cifar.sh fot-status`。中断后重复原命令会从最近一个完整验证点继续，请勿并发写入同一报告。冒烟测试只用 40 张验证图、一个种子和两步更新。正式结果单独写入 `fot-r4-plaintext.json`，冒烟结果写入 `fot-r4-plaintext-smoke.json`。旧版 `fot-r4.json` 保留作对照。首次执行新版 `fot` 会从零提示重新开始，沿用现有的分类头和数据。

- 复用原始特征蒸馏学生和公开 Adam 分类头，固定全部权重。先核对零提示的逐图预测与缓存是否一致。验证沿用 FP32 骨干和 CPU FP64 分类头。训练查询使用 FP32，基底和 Adam 状态使用 FP64。
- 沿用[原 FoT](GRID_FOT.md) 的 random-r4。公开正交基底将 4 个零初始化系数展开为 196×768 的加性 patch 提示。每步在同批图像上使用单位球面方向做正负两次前向，按 CE 差更新系数。BS 4，扰动半径 0.1，学习率 0.03，Adam 的 ε 为 0.01。仅在这组明文 FoT 中，FP64 Adam 对 |c| 和 |z| 超过 8 的情况记录首次步数、累计步数和峰值，按原值更新，不裁剪。状态命令将优化器统计与验证激活越界分开显示。非有限系数或优化器状态会中止训练。该实验不验证三方定点协议，其他调用仍默认执行原有范围检查。
- 三个种子 20261107、20261108、20261109 依次完成各里程碑。每个种子训练一轮，轮换三个训练分片，保留末尾小批，共 40,000 张、10,002 步、20,004 次训练前向。验证调用另计。每次验证保存系数、Adam 状态、基底摘要和验证结果。
- 主要看末步三个种子的平均 Top-1 相对无提示的变化及各自涨跌。中间点用来观察曲线。第 400 步的 20261108 与默认 Full LOZO 使用同一数据顺序和训练查询数。每净增一张正确分类对应 0.02 个百分点。若 CE 降低但净增为零，只说明 CE 改善。仅在验证时记录激活范围，官方测试集未参与。

## CIFAR-10 随机分类头与监督式 FOZO

这个明文实验回答两个问题。随机分类头能否只用零阶更新学会分类？在相同的分类头更新方法下，加入可学习的提示 token 能否进一步提高准确率？

仅依赖原始 ImageNet 特征蒸馏学生和 CIFAR-10 数据划分，可以直接启动。无需运行 `probe` 或 `all`。不加载公开分类头，不用 5,000 张公开图训练。训练使用三个分片共 40,000 张图，验证使用固定 5,000 张图。官方测试集保持封存。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export HATTN_IN_OUT="$HOME/home/tmp/hattn-b16-imagenet-subset-36-v1"
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar.sh fozo-smoke &&
bash s-vit/fot_transfer/run_g2_cifar.sh fozo
```

在同一目录和环境另开终端查看正式进度。

```bash
bash s-vit/fot_transfer/run_g2_cifar.sh fozo-status
```

| 实验 | 更新对象 | 训练参数量 | 估计方法 |
|---|---|---:|---|
| lozo_head | 分类头 | 7,690 | LOZO，秩 4，刷新间隔 100 |
| fozo_head | 分类头 | 7,690 | 单方向高斯双边差分，SGD |
| fozo_joint | 分类头和 3 个提示 token | 9,994 | 单方向高斯双边差分，两组参数共享同一个损失差，SGD |

- 每个种子从同一份高斯随机权重（标准差 0.001）和全零偏置开始。实际初始准确率由第 0 步测量。联合组另插入 3×768 个提示参数。位置编码后在 CLS 和图像块之间插入提示。RSA、LSA 处理整个序列，Mixer 仅重排图像块。逐层 G2 和残差路径沿用已蒸馏的模型。
- 三组共用样本和顺序。两个 FOZO 组每步共用相同的分类头扰动，提示方向独立生成。头的学习率 1e-4、扰动尺度 1e-3。为适应模型的残差缩放系数 s，提示初始标准差为 0.05s，扰动尺度为 0.01s，学习率为 0.001s²。这些是首轮实验值。正负交叉熵之差除以各组的两倍扰动尺度后，分别乘对应方向更新。LOZO 沿用额外的 1/r 系数。
- 每个训练步共计算三次骨干前向。两个单头组共用一次无提示特征提取，各算两次头损失。联合组正负各走一次完整的模型。验证单独统计，训练样本特征不会写入磁盘。
- 默认 BS=4，每种子 1 轮，保留小批。三个种子按 0、400、1,200、2,400、4,800、7,200、10,002 步分段推进。每种子每组最终有 20,004 次训练损失查询。先比较各自末步对第 0 步的增益，再看联合组与 FOZO 单头的配对差。联合组移除提示的结果衡量同一分类头推理时对提示的依赖。它与单头独立训练对照的含义不同。
- 默认结果在 `~/home/tmp/hattn-b16-feature-g2-cifar10-v1/fozo-random-v1/`。每个验证点保存小型权重和报告，冒烟测试写入独立的 `smoke/`。原命令可从最近一次完整验证恢复，已完成的组会跳过。一次只启动一个训练进程。修改轮数或批量时使用新的 `--run-name`，例如 `fozo --epochs 2 --run-name fozo-random-2ep`，查看时也传相同的 `--run-name`。验证时打印范围检查结果，不代表已验证 MPC。

## CIFAR-10 精确输出梯度 + Adam

本组与 CIFAR-100 的 `logits-v1` 中 `exact_adam` 对齐。冻结 G2，按三个训练分片和一个验证分片提取 FP32 CLS 特征。首次正式运行共提取 45,000 张，缓存约 132 MiB，含明文特征及标签，仅用于明文实验。旧 `probe` 只使用公开图训练，不能用其分类头接续本实验。这里不使用公开图，不读取测试集。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar.sh exact-adam-smoke &&
bash s-vit/fot_transfer/run_g2_cifar.sh exact-adam
```

在相同环境下查看特征提取进度、数值越界、各种子结果和逐轮均值。

```bash
bash s-vit/fot_transfer/run_g2_cifar.sh exact-adam-status
```

分类头权重按标准差 0.001 随机初始化，偏置为零。使用三个种子 20261107、20261108、20261109，BS=4，每轮 10,002 步。输出梯度为 softmax 概率减独热标签，按实际批大小平均分类头梯度。Adam 学习率 0.001，β=(0.9, 0.999)，ε=1e-8，无权重衰减。主结果取第 5 轮的验证 Top-1 均值和样本标准差。

正式结果保存到 `$G2_CIFAR_OUT/exact-adam-v1/` 的 `report.json` 及 `summary.md`。原命令可复用完整特征分片和已保存的整轮检查点。冒烟测试单独使用 `exact-adam-smoke-v1/`，每个训练分片取 5 张，验证 40 张，训练一个种子一轮。

## CIFAR-100 随机分类头与提示联合训练

沿用 CIFAR-10 五轮实验的 G2 骨干、三个种子和三组更新方法。分类头扩展到 100 个细分类，单头更新 76,900 个参数，联合组更新 79,204 个参数。每类 500 张训练图中，400 张用于微调，50 张用于验证，50 张留作公开集，本轮不使用。官方测试集不参与训练和选模。

在 cx-1 上先准备数据。脚本校验已有的 Python 版压缩包，缺失时从[多伦多大学](https://www.cs.toronto.edu/~kriz/cifar.html)下载约 161 MiB。默认路径为 `~/home/datasets/cifar-100-python.tar.gz`，其他位置可通过 `CIFAR100_ARCHIVE` 指定。校验失败时保留原文件。划分记录默认写入 `~/home/tmp/cifar100-transfer-splits-v1.json`。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
bash s-vit/fot_transfer/run_g2_cifar100.sh prepare
```

确认输出包含 `Verified CIFAR-100` 和 `Fine labels 100` 后，在同一终端运行。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh fozo-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh fozo
```

默认 BS=4，保留各方末尾的小批，每个种子每组 5 轮共 50,010 步，100,020 次训练损失查询。报告保存在 `~/home/tmp/hattn-b16-feature-g2-cifar100-v1/fozo-random-5ep-v1/`。在另一终端进入相同目录和环境后查看进度。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh fozo-status
```

### CIFAR-100 冻结特征诊断

本实验评估随机初始化的 100 类线性头。每个种子共用相同的初始分类头和每轮批次顺序，保留各分片末尾的小批。三组新实验都冻结骨干，BS=4，5 轮共 50,010 步。比较第 5 轮固定验证集的 Top-1 和 CE，同时报告第 0 至 5 轮的准确率。种子为 20261107、20261108、20261109。

| 组别 | 冻结骨干 | 分类头优化方法 | 学习率 | 数据来源 |
|---|---|---|---:|---|
| A | 异构 G2 | Adam | 1e-3 | 新训练 |
| B | 异构 G2 | 一阶 SGD，无动量 | 1e-4 | 新训练 |
| C | 异构 G2 | FOZO Head | 1e-4 | 已有报告 |
| D | 异构 G2 | LOZO Head | 1e-4 | 已有报告 |
| E | 原始 ImageNet-21K ViT-B/16 | Adam | 1e-3 | 新训练 |

在服务器的仓库根目录执行。原始权重默认从 `~/home/models/ViT-B_16.npz` 读取，可用 `VIT21K_CHECKPOINT` 指定。G2 使用与 FOZO 相同的 `HATTN_IN_OUT` 和特征蒸馏权重。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh diagnose-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh diagnose
```

同一目录下另开终端查看正式进度。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh diagnose-status
```

两套骨干各提取一次 40,000 张训练图和 5,000 张验证图的最终 CLS 特征。缓存包含明文特征及标签，约 265 MiB，保存在 `$G2_CIFAR100_OUT/diagnose-v1/`。正式报告为同目录的 `report.json`，冒烟测试独立写到 `diagnose-smoke-v1/`。默认使用 GPU 按 16 张提取，分类头在 CPU 上以 FP32 训练。原命令重启可复用已完成的特征分片和已跑完的组别与种子，未完成的单个种子从头训练。脚本仅在 `fozo-random-5ep-v1/report.json` 已完成且权重、划分、种子、训练配置等匹配时引入 C、D 的末步结果。

重点看 B−C 和 E−A 的逐种子差值。B−C 反映当前训练预算下精确梯度与单方向估计的差距，缓存提取批量和计算设备不同可能带来微小浮点差异。E−A 反映两套骨干在相同 Adam 设置下的迁移表现差距，包含结构替换、蒸馏和 G2 转换的综合影响。A−B 同时改变优化器和学习率。各组结果均限于明文验证集。

### CIFAR-100 多方向 FOZO 单头实验

在已完成 `diagnose` 的服务器上，沿用同一 `G2_CIFAR100_OUT`。脚本先核对 `diagnose-v1/report.json` 和四个 G2 特征文件的 SHA-256、数据维度和类别分布。无需重新提取特征。冒烟测试也使用正式诊断缓存，取各分片前 5 张训练图，共 6 步。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh multiq-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh multiq
```

查看正式进度和结果。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh multiq-status
```

每组训练相同的 100 类线性头，BS=4，5 轮共 50,010 步。学习率为 1e-4，扰动尺度为 1e-3。每步在同一批次和同一中心点计算 q 对正负交叉熵，平均 q 个方向的估计后更新一次权重和偏置。各组共用前 q 个高斯方向，各自维护独立的分类头。第一个方向使用原 FOZO Head 的随机种子和生成方式。缓存特征和分开计算中心与扰动投影会引入浮点差异，因此按同一缓存重跑 q=1 作为配对基线。

| q | 每步损失查询 | 5 轮每种子损失查询 |
|---:|---:|---:|
| 1 | 2 | 100,020 |
| 4 | 8 | 400,080 |
| 8 | 16 | 800,160 |
| 16 | 32 | 1,600,320 |
| 32 | 64 | 3,200,640 |
| 64 | 128 | 6,401,280 |

先用 20261107 筛选。第 5 轮验证 Top-1 达到 70% 的所有多方向组进入复核。若均未达标，选 Top-1 最高的一组，同分依次优先较低 CE 和较小 q。用 20261108、20261109 补跑这些组和 q=1。最终报告区分单种子结果与三种子均值，并给出相对缓存基线的配对差。筛选种子也计入均值，最小达标 q 仅限已复核的配置。共用 5,000 张验证图，官方测试集未参与。

正式输出为 `$G2_CIFAR100_OUT/multiq-v1/report.json` 和每轮的分类头权重。冒烟结果在 `multiq-smoke-v1/`。原命令可从最近完成的轮次继续。程序记录 PyTorch 峰值显存。训练查询不含验证，明文特征缓存和不同组间共用投影的耗时不能直接换算为 MPC 开销。

### CIFAR-100 按类别分组的纯零阶分类头实验

沿用 `G2_CIFAR100_OUT`（默认 `~/home/tmp/hattn-b16-feature-g2-cifar100-v1`）。只读已完成的 `diagnose-v1` 中的 G2 特征，校验文件摘要、类别分布和划分大小。三个种子各跑 5 轮，每轮 10,002 步，BS=4。验证用 5,000 张图，官方测试集保持关闭。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar100.sh blocks-smoke
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_g2_cifar100.sh blocks
bash s-vit/fot_transfer/run_g2_cifar100.sh blocks-status
```

自检用每个训练分片前 5 张图，写入 `blocks-smoke-v1/`。正式结果在 `blocks-v1/report.json`，每 1,000 步更新进度，重复同一命令从最近完成的轮次恢复权重和动量。所有配置在同一进程批量执行。

将偏置作为分类头 W 的最后一列，特征 X 末尾补 1，方向矩阵 U 取标准高斯。每次双边差分都使用同一小批的完整 100 类平均交叉熵，σ=0.001。仅通过参数空间差分更新分类头。

- `denseK` 每步抽 K 个完整方向，平均 K 个估计。
- `blockK` 每步随机打乱类别，均衡划为 K 个互斥组，分组与标签无关。每组只扰动 W 的对应行，其他类别保持中心值。每行只属于一组，拼接各组估计时不除以 K。
- 由 X(W±σU)ᵀ = XWᵀ ± σXUᵀ，对 XUᵀ 按列加掩码即可得到各组的扰动量。独立运行时每个配置每步均需一次中心投影，扰动投影和批损失查询另计。整头与分组方法共用相同的随机分类头初值、批次顺序和首个完整方向。

| 配置 | K | 每步批损失查询 | 每步扰动投影 | 学习率 | 动量 |
| --- | --- | --- | --- | --- | --- |
| sgd_dense1 | 1 | 2 | 1 | 1e-4 | 0 |
| sgd_denseK / sgd_blockK | 4、16、64、100 | 2K | K / 1 | 1e-4 | 0 |
| mom_denseK / mom_blockK | 64、100 | 2K | K / 1 | 3e-4 | 0.9 |
| mom_row4 | 100 类各 4 个方向 | 800 | 4 | 3e-4 | 0.9 |

主对照为 `mom_block64` 与 `mom_dense64`，沿用前期 E64 设置，每组每种子各有 6,401,280 次训练批损失查询。对照组重跑，保留前 64 个方向的抽样规则，投影用 FP32、损失和差值用 FP64。比较末轮各种子 Top-1 配对差和平均 CE。`mom_row4` 在每个类别内平均 4 次估计，查询预算更高，单独报告。

初始化时，每个种子取首轮前 32 个训练批，对同一批独立估计两次，用两次估计之差的平方范数的一半估计条件协方差的迹，再跨批取均值。诊断使用独立随机流，计数单独保存在 `initial_noise`。方差比为分组与整头初始方差均值之比，仅衡量初始化时的随机波动，不衡量估计偏差。

此阶段固定骨干，新增骨干前向为零。尚未验证骨干正负扰动产生两份不同特征时的联合更新，也未测量三方开销。

### 多方向 FOZO 优化器对照与分类头诊断

在完成 `diagnose` 和 `multiq` 的服务器上，使用之前的输出目录和设备类型。正式实验需要 `diagnose-v1` 下的 G2 特征缓存、`multiq-v1/report.json` 及三个种子的第 5 轮权重。此前首种子跑完全部方向数，后两个只跑了 q=1、64。程序会校验输入、复用已有 SGD 结果，再补齐后两个种子的 q=16、32。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh optim-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh optim
```

在相同目录和环境中查看进度。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh optim-status
```

各组都使用高斯双边差分估计分类头权重与偏置的梯度，同一批次先平均 q 个方向的估计，每步更新一次。沿用原实验的初始化、样本顺序和每步 64 个方向中的前 q 个。BS=4，扰动尺度 1e-3，统一学习率 1e-4，5 轮共 50,010 步。三个种子为 20261107、20261108、20261109。以下比较固定了名义学习率，各优化器实际步长会有差异。

| 优化器 | 方向数 q | 设置 |
|---|---|---|
| SGD | 16、32、64 | 无动量 |
| Momentum SGD | 16、32 | 经典动量 0.9，累积梯度，不用 Nesterov |
| ZO-Adam | 16、32、64 | β₁=0.9，β₂=0.999，ε=1e-8，带偏差修正，无权重衰减 |

主指标为第 5 轮验证 Top-1 和 CE。配对增益按相同 q 和种子减去零阶 SGD 对照。每组每种子训练损失查询为 2q × 50,010。查询不含验证，本次复用特征，新增骨干前向次数为零。

诊断在各组末轮权重上额外计算三种预测。设原始 logits 为 Wx+b，μ 是 40,000 张训练图的 CLS 特征均值。去偏置使用 Wx，中心化使用 W(x−μ)+b，两者同时使用 W(x−μ)。这些推理时调整单独报告，不参与训练或替换主指标。另记录每张图各类 logits 标准差的均值、固定偏移 Wμ+b 的类间标准差、正确类得分减最强错误类得分的间隔及分位数。诊断也包含上一轮已有的小 q 对照，按实际种子数汇总。

正式报告与每轮权重、优化器状态写入 `$G2_CIFAR100_OUT/optim-v1/`，中断后运行原命令即可从最近完成的轮次恢复。冒烟测试使用每个训练分片前 5 张图，单独写入 `optim-smoke-v1/`。所有结果限于明文验证集。

### CIFAR-100 有效学习率与训练长度

在已有 `diagnose-v1`、`multiq-v1` 和 `optim-v1` 的机器上沿用相同设备和输出目录。正式命令先核对 G2 特征缓存、两轮实验报告和各自第 5 轮检查点，再一次执行两个阶段。原来的实验目录只读。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh lr-length-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh lr-length
```

在同一环境中查看中间进度和统计。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh lr-length-status
```

第一阶段沿用 BS=4、扰动尺度 1e-3、三个种子和每步 64 个高斯方向中的前 q 个。所有组使用同一份初始化规则和训练顺序，仅更新线性分类头和偏置。A、B 复用已完成的结果，G 在报告中也记作 B64。

| 组别 | q | 更新方法 | 名义学习率 | 持续同向梯度下的近似有效学习率 |
|---|---:|---|---:|---:|
| A | 32 | SGD | 1e-4 | 1e-4 |
| B | 32 | Momentum | 1e-4 | 1e-3 |
| C | 32 | SGD | 1e-3 | 1e-3 |
| D | 32 | Momentum | 1e-5 | 1e-4 |
| E | 32 | Momentum | 3e-4 | 3e-3 |
| F | 32 | Momentum | 1e-3 | 1e-2 |
| G | 64 | Momentum | 1e-4 | 1e-3 |

经典动量系数 β=0.9。η/(1−β) 表示梯度持续不变时的稳态缩放。D−A 和 B−C 比较相同稳态缩放下的 Top-1 配对差，B−A 比较相同名义学习率。实际梯度随批次变化，这些配对无法严格等同每步位移。

第二阶段在 A 至 F 中按第 5 轮三种子平均验证 Top-1 选出一组。并列时优先选择平均 CE 较低者，再按字母顺序。固定选中的更新方法和学习率，比较 q=16、32、64。已有前 5 轮的配置直接恢复分类头及动量，其他配置先补齐前 5 轮。各组训练至第 20 轮，每轮评价，列出第 5、10、20 轮结果。

每轮 10,002 步，每步 2q 次训练损失查询。q=16 训练 20 轮、q=32 训练 10 轮和 q=64 训练 5 轮均为每种子 6,401,280 次查询。报告额外给出验证 Top-1 三种子均值达到 80% 的最低观测查询量。查询量按完整训练轨迹累计，包含复用的轮次，不含验证。同一验证集用于选择和比较，官方测试集未使用。

正式报告为 `$G2_CIFAR100_OUT/lr-length-v1/report.json`。中断后执行原命令可恢复至最近完整轮次。冒烟测试使用缓存的每个训练分片前 5 张图，单种子跑通两阶段，结果单独写入 `lr-length-smoke-v1/`。

### CIFAR-100 输出空间双边差分与精确分类头对照

在已完成 `diagnose-v1` 和 `lr-length-v1` 的机器上执行。沿用 `G2_CIFAR100_OUT`，只读原有特征缓存及报告。训练和验证均不调用骨干，不读取官方测试集。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh logits-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh logits
```

查看进度、末轮配对差和达到 75%、80% 的最小已测 q。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh logits-status
```

| 组别 | 方法 | q | 学习率 | 轮数 |
|---|---|---|---|---|
| A | 复用参数空间 FOZO E64，Momentum 0.9 | 64 | 3e-4 | 5、20 |
| B 至 G | Logits-ZO + SGD | 1、4、8、16、32、64 | 3e-3 | 5 |
| H | 精确输出梯度 + SGD | — | 3e-3 | 5 |
| I | 精确输出梯度 + Adam | — | 1e-3 | 5 |

新组使用相同的三种子随机分类头、训练顺序和 BS=4。SGD 取旧 E64 在持续同向梯度下的稳态学习率，实际逐步更新不同。B 至 G 与 H 的比较用于估计梯度近似的影响。I 沿用原一阶 Adam 学习率。A 的第 20 轮仅供参考，轮数和计算方式不同。

对每个样本，先用固定的 768 维特征计算一次 100 维 logits。每个样本独立采样 64 个标准高斯方向，各组共用前 q 个。沿每个方向以 σ=1e-3 扰动 logits，使用双精度计算正负交叉熵之差，除以 2σ 后乘回方向，取 q 个方向的均值。H、I 用 softmax 减独热标签得到精确输出梯度。各组均对逐样本输出梯度与补 1 特征的外积取批均值，末批按实际样本数计算。该方法利用线性层解析结构，仅在输出空间使用零阶估计。

每组每种子 5 轮共处理 200,000 个训练样本，分类头批前向 50,010 次。每个零阶组另有 2q × 50,010 次本地差分批损失计算，H、I 无差分查询。验证不计入这些数字。明文试验未实现秘密共享的向量更新，也未测量 MPC 时间或通信量。

正式报告为 `$G2_CIFAR100_OUT/logits-v1/report.json`。每轮保存权重和 Adam 状态，重跑同一命令从最近完整轮次恢复。冒烟测试仅用首个种子和各训练分片前 5 张图，单独保存到 `logits-smoke-v1/`。

### CIFAR-100 输出空间双边差分 + Adam

在已完成 `logits` 的机器上沿用相同的设备和 `G2_CIFAR100_OUT`。先验证入口，再运行三种子明文实验。

```bash
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_cifar100.sh logits-adam-smoke &&
bash s-vit/fot_transfer/run_g2_cifar100.sh logits-adam
```

查看进度和末轮配对结果。

```bash
bash s-vit/fot_transfer/run_g2_cifar100.sh logits-adam-status
```

- 正式实验只读 `diagnose-v1` 的 G2 特征和 `logits-v1/report.json` 的对照结果。每个种子从与前次相同的随机分类头开始，复用样本顺序及每个样本的高斯方向生成规则。只训练 q=1、4、8、16、32、64 的 Logits-ZO + Adam，各组独立维护分类头及 Adam 状态。
- 延续 BS=4、σ=1e-3、5 轮、每种子每组 50,010 个分类头批前向和 2q × 50,010 次本地差分批损失计算。Adam 与精确输出梯度 Adam 使用相同的学习率 1e-3、β=(0.9, 0.999)、ε=1e-8 和零权重衰减。无新增骨干前向，不读取官方测试集。
- 主要比较第 5 轮三种子平均验证 Top-1 相对精确 Adam 的差距。另报告同 q 下相对上一轮 SGD 的配对差，后者学习率为 3e-3，差异同时包含优化器和学习率变化。列出末轮均值达到 80%、82%、84% 的最小已测 q。
- 正式报告位于 `$G2_CIFAR100_OUT/logits-adam-v1/report.json`。中断后重跑正式命令从最近完整轮次恢复。冒烟测试在 `logits-adam-smoke-v1/` 单独运行单种子、15 张训练图和 1 轮，不参与比较。
