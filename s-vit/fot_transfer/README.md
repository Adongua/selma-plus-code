# CIFAR-10 迁移实验（明文研究原型）

本目录独立于 `training/`、`fot_image/` 的已有训练方案。目标是在相同的预训练 λ=0.5 hAttention ViT、公开校准头、数据和任务条件下，比较无提示、原 FoT、MAE-CNN + 零阶、MAE-CNN + 一阶 Adam。三方开销和准确率并非本实验范围；当前仅实现明文。

标准 ViT-B/16 的独立对照见 [ImageNet-21K 冻结骨干与零阶分类头](VIT21K.md)。

## ViTLite 在 CIFAR-10 和 CIFAR-100 上的线性探测

运行入口为 `run_vitlite_lp.sh`。该明文实验使用三方开销实验中的固定 hAttention ViTLite，9 层、12 头、192 维、64×64 输入。默认读取 `~/home/tmp/hattention-distill-0.5-resume200-v1/epoch-0189.pt` 和仓库内的 `mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar`，加载时校验两者的关联。可通过 `VITLITE_STUDENT`、`VITLITE_CHECKPOINT` 指定路径。该学生的训练数据来自 Tiny-ImageNet，内部划分与上游训练样本的重叠需单独核查。

复用 ViT-B/16 的 CIFAR 划分，每个数据集包含 40,000 张训练图和 5,000 张内部验证图。公开集和官方测试集不参与。图像按 ViTLite 的预处理方式缩放和归一化。每个分片只提取一次 FP32 CLS 特征，随后在 CPU 上训练随机初始化的分类头。使用精确梯度和 Adam，学习率 1e-3，BS=4，种子为 20261107、20261108、20261109。每个种子训练 5 轮，共 50,010 步，报告末轮验证 Top-1 的均值和样本标准差。

在服务器仓库根目录选择下列命令。单卡顺序处理两个数据集，两张卡可同时处理。只需一个数据集时在模式后附加 `cifar10` 或 `cifar100`。

```bash
# 先用每方 5 张训练图、100 张验证图检查流程
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_vitlite_lp.sh smoke
# 正式实验任选一种启动方式
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_vitlite_lp.sh run
CUDA_VISIBLE_DEVICES=0,1 bash s-vit/fot_transfer/run_vitlite_lp.sh run
VITLITE_DEVICE=cpu bash s-vit/fot_transfer/run_vitlite_lp.sh run
# 查询两组正式结果
bash s-vit/fot_transfer/run_vitlite_lp.sh status
```

默认输出为 `~/home/tmp/vitlite-cifar-lp-v1/`，可用 `VITLITE_LP_OUT` 覆盖。日志位于 `logs/`，各数据集的 `smoke/` 与 `train/` 分别存放短测、正式结果。中断后重用相同命令，已完成的特征分片和分类头轮次可复用。若显存紧张，首次运行时设置 `VITLITE_EVAL_BATCH=4` 可减小特征提取批量。明文缓存含特征和标签，验证范围记录仅用于数值诊断。

## ViTLite 在 CIFAR-10 和 CIFAR-100 上的 MeZO 微调

`run_vitlite_mezo.sh` 复用上述 LP 实验的 64×64 输入、学生权重、数据划分和三方轮换顺序。同一种子下三组与 LP 从相同的随机分类头开始，权重初始化标准差为 0.001，偏置为零。每步在同一批数据上沿一个联合高斯方向做正、负两次完整前向，用两次平均交叉熵的差值更新全部可训练参数。分类头也使用 MeZO。每步重新计算骨干特征。

| 方法 | 更新范围 | 学习率 | 扰动尺度 | CIFAR-10 参数量 | CIFAR-100 参数量 |
| --- | --- | ---: | ---: | ---: | ---: |
| zo-sft | 全部骨干参数和分类头 | 1e-5 | 1e-4 | 2,729,290 | 2,746,660 |
| zo-pt | CLS 后的 3 个浅层提示 token 和分类头 | 1e-4 | 1e-3 | 2,506 | 19,876 |
| zo-lora | 9 层 Q、V 的 LoRA 矩阵和分类头，秩与 α 均为 4 | 1e-4 | 1e-3 | 29,578 | 46,948 |

在服务器仓库根目录先跑 CIFAR-10。下例使用 3 张卡，每卡同时运行一个方法。如果只指定一张卡，三个方法会依次执行。

```bash
script=s-vit/fot_transfer/run_vitlite_mezo.sh
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" smoke cifar10
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" pilot cifar10
bash "$script" status cifar10
# 检查预实验后从已保存的验证点继续
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" run cifar10
```

- `smoke` 单种子 2 步，在 100 张类别均衡的验证图上检查流程，单独保存。
- `pilot` 种子 20261107，BS=4，训练 1,200 步。第 0、400、1,200 步均评估 5,000 张验证图。
- `run` 对上述三个种子各训练 5 轮。首个种子可从预实验续跑，另两个种子独立初始化。保留每方尾批，每轮 10,002 步，每种子总共 50,010 步、100,020 次训练批前向。以第 5 轮三种子的验证 Top-1 均值和样本标准差为主结果。
- `status` 读取预实验或正式结果。检查各方法的状态是否为 `completed`、末步是否达到 50,010 且 n=3。报告区分初始和当前的越界位置与取值范围。明文验证中的越界需要在三方实验前单独核查。

数据集参数可换成 `cifar100` 或 `both`，末尾可加单个方法名，例如 `bash "$script" status cifar100 zo-pt`。省略数据集时，训练仅跑 CIFAR-10，查询默认列出六组。输出根目录默认为 `~/home/tmp/vitlite-cifar-mezo-v1`，可用 `VITLITE_MEZO_OUT` 指定。日志位于 `logs/<数据集>-<方法>-<阶段>.log`，报告位于 `<数据集>/train/<方法>/report.json`。中断后重复原命令可从最近一次保存的验证点恢复。变更权重、划分或训练配置时使用新目录。

### ViTLite 在 CIFAR-10 上的低学习率对照

首轮配置下，ZO-SFT 和 ZO-LoRA 从第一轮到第二轮的验证准确率大幅下降。用 `run_vitlite_mezo_lr.sh` 检查降低学习率后训练能否保持稳定。沿用原实验的种子 20261107、初始化、数据顺序、BS=4、双边差分和扰动尺度。每组同时降低分类头和其余可训练参数的学习率。每组跑 2 轮，共 20,004 步、80,000 个训练样本和 40,008 次训练批前向。结果用于选参，五轮三种子结果另行报告。

| 方法 | 原学习率 | 较低学习率 | 较高学习率 | 扰动尺度 |
| --- | ---: | ---: | ---: | ---: |
| ZO-SFT | 1e-5 | A · 1e-6 | B · 3e-6 | 1e-4 |
| ZO-PT | 1e-4 | C · 1e-5 | D · 3e-5 | 1e-3 |
| ZO-LoRA | 1e-4 | E · 1e-5 | F · 3e-5 | 1e-3 |

```bash
script=s-vit/fot_transfer/run_vitlite_mezo_lr.sh
# 可选，每种方法选一组做两步短测
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" smoke A C E
# 六组依次分配到指定的空闲卡，每卡同时运行一组
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" run
bash "$script" status
```

可在 `run` 或 `status` 后指定组别，例如 `run A B`。中断后重复同一启动命令，从最近一次验证点恢复，已完成组自动跳过。输出默认在 `~/home/tmp/vitlite-cifar10-mezo-lr-v1/`，可通过 `VITLITE_MEZO_LR_OUT` 修改。日志在 `logs/<组别>-run.log`，报告在 `cifar10/train/<组别>/report.json`。短测使用独立的 `cifar10/smoke/` 目录。脚本只读原五轮实验目录（可用 `VITLITE_MEZO_OUT` 指定），配置匹配时显示同方法、同种子、同轮次的 Top-1 差值。

保留第 0、400、1,200 和 4,800 步的验证，另外每 1,667 步评估 5,000 张验证图，覆盖两个轮末。每次记录分类头和其余可训练参数相对初始化的 L2 位移，LoRA 包含 A、B 两个矩阵。方向系数 `c = (CE+ - CE-) / (2σ)` 的均值、绝对值均值、均方根、最大绝对值及其步数按相邻验证点间的所有更新统计。新增越界位置以第 0 步为参照。首次观测步数只表示首次在验证时发现该问题，不能精确定位到触发越界的训练步。

### ViTLite 在 CIFAR-10 上的五轮复验

按两轮验证 Top-1 选取 B（ZO-SFT，3e-6）、D（ZO-PT，3e-5）、F（ZO-LoRA，3e-5）。保留 BS=4、原扰动尺度和验证频率。每组使用三个种子，每个种子共 50,010 步、200,000 个训练样本和 100,020 次训练批前向。

```bash
script=s-vit/fot_transfer/run_vitlite_mezo_lr.sh
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" confirm
bash "$script" confirm-status
```

默认分配 B、D、F 三组，每卡同时跑一组，同组各种子顺序执行。可指定单组，例如 `confirm B` 或 `confirm-status B`。首次执行时，从 `cifar10/train/<组别>/` 读取种子 20261107 已完成的两轮报告和检查点。脚本核对配置、训练步数、样本数、查询数和验证记录后，在 `cifar10/confirm/<组别>/` 中从第 20,005 步继续。种子 20261108 和 20261109 分别从各自的初始化开始。请沿用选参时的 `VITLITE_MEZO_LR_OUT`、数据和权重路径及验证批量设置。

日志在 `logs/<组别>-confirm.log`，正式报告在 `cifar10/confirm/<组别>/report.json`。中断后重复 `confirm`，优先恢复本组的正式检查点。原 `status` 仍查两轮结果。`confirm-status` 可在训练期间查看各轮已完成的种子数、Top-1 均值与样本标准差、平均 CE 和越界情况。主表取各组 `completed` 且第 5 轮 `n=3` 的结果。另列未参与选参的两个种子的末轮均值，若原学习率下的五轮报告匹配，还会显示三种子的配对差值。

### ViTLite 在 CIFAR-100 上复用 CIFAR-10 选出的学习率

在 `run_vitlite_mezo_lr.sh` 的模式后指定 `cifar100`，默认同时提交 B、D、F。省略数据集仍按上面的 CIFAR-10 流程执行。原始学习率实验 `run_vitlite_mezo.sh` 的行为不变。

| 组别 | 方法 | 共同学习率 | 扰动尺度 | 训练参数量（含分类头） |
| --- | --- | ---: | ---: | ---: |
| B | ZO-SFT | 3e-6 | 1e-4 | 2,746,660 |
| D | ZO-PT | 3e-5 | 1e-3 | 19,876 |
| F | ZO-LoRA | 3e-5 | 1e-3 | 46,948 |

复用 ViTLite CIFAR-100 线性探测的学生权重、40,000 张训练图和 5,000 张内部验证图。各组使用相同的随机初始化分类头，分类头和其余可训练参数联合做双边 MeZO 更新。BS=4，每步两次训练批前向。先用种子 20261107 预实验两轮，共 20,004 步。查看 Top-1、CE、方向系数和相对第 0 步新增的越界位置。

```bash
script=s-vit/fot_transfer/run_vitlite_mezo_lr.sh
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" run cifar100
bash "$script" status cifar100
```

预实验完成后，`confirm` 会校验各组的两轮检查点。第一个种子从第 20,005 步继续，另两个种子 20261108、20261109 从头训练。每种子五轮共 50,010 步，报告第 5 轮三个种子的验证 Top-1 均值和样本标准差。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash "$script" confirm cifar100
bash "$script" confirm-status cifar100
```

可在 `cifar100` 后追加组别，例如 `run cifar100 D F`。按空闲卡号设置 `CUDA_VISIBLE_DEVICES`，卡数不足时自动排队。默认输出目录为 `~/home/tmp/vitlite-cifar100-mezo-lr-v1/`，可用 `VITLITE_CIFAR100_MEZO_LR_OUT` 指定。日志位于 `logs/`，预实验和五轮报告分别位于 `cifar100/train/<组别>/report.json` 与 `cifar100/confirm/<组别>/report.json`。中断后重复相同命令可从最近保存的验证点继续。

### ViTLite 在 CIFAR-100 上的大批量 MeZO

使用 `run_vitlite_cifar100_mezo.sh`，本节的 A–D 是大批量实验的独立组名。采用与 BS=4 相同的 ViTLite 学生权重、64×64 双三次缩放、归一化和 40,000 张训练图。分类头权重从标准差为 0.001 的零均值正态分布初始化，偏置初始化为零。分类头和其他可训练参数共同使用单方向双边差分。每步在同一批 256 张图像上正负各前向一次。每个分片沿用原来的打乱顺序，轮流取批，尾批从该分片的下一次排列补足。

| 组别 | 方法 | 共同学习率 | 扰动尺度 | 对应的 BS=4 组别 |
| --- | --- | ---: | ---: | --- |
| A | ZO-SFT | 3e-6 | 1e-4 | B |
| B | ZO-SFT | 1e-5 | 1e-4 | 无 |
| C | ZO-PT | 3e-5 | 1e-3 | D |
| D | ZO-LoRA | 3e-5 | 1e-3 | F |

在服务器仓库根目录运行，按空闲卡号调整 `CUDA_VISIBLE_DEVICES`。每张卡同时运行一组，剩余任务自动排队。模式后可追加组名，例如 `pilot A C D`。

```bash
script=s-vit/fot_transfer/run_vitlite_cifar100_mezo.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 bash "$script" pilot
bash "$script" status
```

- `smoke` 用单独的目录自检两步，验证时每类一张图。其余阶段使用 5,000 张内部验证图，不读取官方测试集。
- `pilot` 使用种子 20261107，每组 5,000 步、1,280,000 张次、10,000 次训练批前向。完成状态为 `pilot_only`。
- `status` 记录各验证点的 Top-1、CE、累计训练张次和批前向次数。若同一配置的 BS=4 预实验报告存在，另列种子 20261107 在约 40,000 和 80,000 张次时的对照。BS=256 下第 312、313 步分别是 79,872、80,128 张次。比较第 5,000 步与 BS=4 的两轮结果时，前者累计处理的样本量是后者的 16 倍。
- `run` 从已保存的验证点继续至每组 20,000 步、5,120,000 张次。需要多种子复验时，`confirm A C D` 会为指定组补齐 20261107、20261108 和 20261109。已完成的种子自动跳过，查看结果仍用 `status`。

默认输出目录为 `~/home/tmp/vitlite-cifar100-mezo-bs256-v1/`，可用 `VITLITE_CIFAR100_BATCH_OUT` 修改。日志位于 `logs/<组别>-<模式>.log`，报告位于 `train/<组别>/report.json`。中断后重复原命令即可。BS=4 报告仅用于读取对照，位置沿用 `VITLITE_CIFAR100_MEZO_LR_OUT`。

## 数据与可比性

- 输入官方 CIFAR-10 Python 归档（`cifar-10-python.tar.gz`），验证标准 MD5 `c58f30108f718f92721af3b95e74349a`。加载器在校验后用 Python pickle 读取固定成员，并不解压路径；**只应使用可信来源的官方归档**。MD5 用于检测意外损坏，不是抗攻击的真实性证明。报告另记录归档 SHA-256。
- 按 CIFAR-10 原始类标签顺序：`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。各类分出 500 张作为公开分类头数据、500 张验证，余下 4,000 张交给三方。总量分别是公开 5,000、验证 5,000、三方 13,334 / 13,333 / 13,333；官方 10,000 张测试图只在最终评估阶段解码。数据和种子固定，并校验无重复、无遗漏。
- 图像从 RGB 32×32 以双三次缩放至 64×64，再使用现有 Tiny-ImageNet 归一化。MAE 编码器按其既有实现反归一化、缩放至 224×224 并提取冻结 CLS 特征。CIFAR 与任何外部预训练数据之间可能存在重复或语义重合；不能未经核查声称每张图在所有预训练阶段都未出现过。
- 公开分类头从冻结 ViT 的 CLS 特征训练 `192→10`；按验证集 loss 选取分类头，之后对所有提示方案**共同冻结**。因此无提示起点已经用 5,000 张公开目标数据做过分类头准备，不是零样本。提示训练阶段三方只轮换各自的训练数据；选择提示 checkpoint 时仅使用验证集，测试命令须读取固定的选择记录。
- 微调期间默认从 5,000 张验证图中取类别均衡的 1,000 张，所有方法复用相同样本；`--val-samples 0` 使用全部。所选头曾用完整 5,000 张验证数据选 epoch，因此验证集是模型选择集，不是最终测试集。正式报告使用官方 test，且不要根据 test 再调参。
- 原 FoT 使用 4 维 patch 提示与球面 SPSA + Adam；图像 ZO 使用 91 参数 CNN、Rademacher SPSA-GC；一阶图像 Adam 是同 CNN 的明文参照。统一 backbone、分类头、训练轮换、样本顺序及评估；算法、超参数和每步前向次数不同，效果比较不能归因于某个单一变量。
- 此实验使用当前训练脚本的明文 g2、LayerNorm 和异构 attention 参考，开启 GeLU 明文范围放宽时会记录越界次数；不能据此推断三方在越界输入上正确。数据含所有三方明文，仅用于预实验；不是隐私保护训练。

## 依赖与源数据

需要 Python、PyTorch、NumPy、Pillow、transformers（用于 MAE）；无需 torchvision。权重使用服务器原有 `0.3-kd` 和 λ=0.5 第 189 步固定学生及本地 MAE。

本机归档位置：`/Users/adongua/Documents/PythonProject/selma-plus/datasets/cifar-10-python.tar.gz`，SHA-256：`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。在本机将其复制到服务器 `~/home/datasets/`；以下假设服务器对应路径为 `$HOME/home/datasets/cifar-10-python.tar.gz`。

```bash
conda activate selma-plus
cd "$HOME/home/selma-plus-code"
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
export OMP_NUM_THREADS=1
export CIFAR="$HOME/home/datasets/cifar-10-python.tar.gz"
export SPLITS="$HOME/home/tmp/cifar10-transfer-splits-v1.json"
export CKPT="$PWD/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar"
export FIXED="$HOME/home/tmp/hattention-distill-0.5-resume200-v1/epoch-0189.pt"
export MAE="$HOME/home/models/vit-mae-base"
export HEAD_DIR="$HOME/home/tmp/cifar10-transfer-head-v1"
export ROOT="$HOME/home/tmp/cifar10-transfer-v1"
sha256sum "$CIFAR"
```

所有新输出路径必须不存在；重复运行时换目录，不要删除以前的结果。实验会记录并检查归档、划分、分类头及 backbone 的 hash。

## 1. 创建划分

```bash
python -m fot_transfer.prepare --archive "$CIFAR" --output "$SPLITS" \
  --public-per-class 500 --val-per-class 500 --seed 20261109
```

预期 5,000 / 5,000 / 13,334 / 13,333 / 13,333 / 10,000。只生成索引，不复制或修改原始图片。

## 2. 训练并固定公开分类头

确认 GPU 0 空闲后执行。先批量提取公开集和验证集的冻结特征（各 5,000 张），再在缓存特征上训练线性分类头；每 80 张左右输出进度。只用验证 loss 选头，**不读取 test batch**。

```bash
CUDA_VISIBLE_DEVICES=0 python -m fot_transfer.calibrate \
  --archive "$CIFAR" --splits "$SPLITS" --checkpoint "$CKPT" \
  --fixed-student "$FIXED" --mpcvit-root "$PWD/mpcvit" \
  --device cuda --feature-batch-size 8 --epochs 20 --train-batch-size 128 \
  --lr 0.01 --seed 20261109 --allow-plaintext-gelu-out-of-range \
  --output "$HEAD_DIR"
export HEAD="$HEAD_DIR/head.pt"
```

## 3. 在同一数据上训练三种提示

示例为 batch=4、3000 步、每 200 步评估 1,000 张类别均衡验证图；每方法执行 12,000 张训练样本曝光，未必覆盖全部 40,000 张。范围、资源或成本需要先短跑时，可将三条命令的 `--steps` 同时改小并使用新目录。每条在每次评估后保存 `step-NNNNNN.pt`，暂不支持恢复训练。

```bash
for method in baseline image-zo image-adam; do
  if [ "$method" = baseline ]; then
    sigma=0.1
    lr=0.03
  else
    sigma=0.05
    lr=0.001
  fi
  CUDA_VISIBLE_DEVICES=0 python -m fot_transfer.train \
    --method "$method" --archive "$CIFAR" --splits "$SPLITS" \
    --checkpoint "$CKPT" --fixed-student "$FIXED" --mpcvit-root "$PWD/mpcvit" \
    --head "$HEAD" --mae-path "$MAE" --device cuda \
    --steps 3000 --eval-every 200 --batch-size 4 --eval-batch-size 8 --val-samples 1000 \
    --rank 4 --sigma "$sigma" --lr "$lr" --epsilon 0.01 --momentum 0.9 --prompt-scale 0.1 \
    --seed 20261107 --allow-plaintext-gelu-out-of-range \
    --output "$ROOT/$method" || break
done
```

各方法保存 `report.json`、初始指标、每 200 步的 loss/Top-1 和对应参数。记录耗时或使用 16 个 SPSA 方向时应另做等前向预算对照；不能用等步数声称训练开销相同。

## 4. 验证集选择，之后一次性评估测试集

预先固定选择规则：验证 Top-1 最大，若相同则验证 CE 最低，仍相同选较早步骤。该命令不读取 CIFAR test，且要求三种运行的 seed、步数、batch、验证大小与评估间隔一致。

```bash
python -m fot_transfer.select \
  --baseline "$ROOT/baseline" --image-zo "$ROOT/image-zo" --image-adam "$ROOT/image-adam" \
  --output "$ROOT/selection.json"
```

先用验证集的 40 张 smoke，确保评估器可用，**不会读取测试集**：

```bash
CUDA_VISIBLE_DEVICES=0 python -m fot_transfer.evaluate \
  --archive "$CIFAR" --splits "$SPLITS" --checkpoint "$CKPT" --fixed-student "$FIXED" \
  --mpcvit-root "$PWD/mpcvit" --head "$HEAD" --mae-path "$MAE" \
  --selection "$ROOT/selection.json" --device cuda --batch-size 8 \
  --evaluation-split validation --max-samples 40 --allow-plaintext-gelu-out-of-range \
  --output "$ROOT/eval-smoke.json"
```

确认选择和代码后，对完整 10,000 张官方测试图评估一次：

```bash
CUDA_VISIBLE_DEVICES=0 python -m fot_transfer.evaluate \
  --archive "$CIFAR" --splits "$SPLITS" --checkpoint "$CKPT" --fixed-student "$FIXED" \
  --mpcvit-root "$PWD/mpcvit" --head "$HEAD" --mae-path "$MAE" \
  --selection "$ROOT/selection.json" --device cuda --batch-size 8 \
  --evaluation-split test --allow-plaintext-gelu-out-of-range \
  --output "$ROOT/test-report.json"
```

结果含：`no-prompt`、`image-initial`、`baseline`、`image-zo`、`image-adam`。记录 loss、Top-1/Top-5 和相对无提示的成对预测改变计数；只有经过多个独立实验种子、数值范围核验和明确数据来源后才适合推广结论。官方测试被查看后即不再适合用来继续调参。
