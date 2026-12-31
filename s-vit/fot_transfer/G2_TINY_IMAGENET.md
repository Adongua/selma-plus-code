# Tiny-ImageNet 上的 ViT-B/16 明文微调

## 原始 ViT-B/16 的三组一阶基线

使用 `~/home/models/ViT-B_16.npz` 的 Google ImageNet-21K 权重，保留原始注意力、GeLU 和 LayerNorm。三组各自从随机初始化的 200 类分类头开始，复用下文 LP 的 80,000 张训练图和 10,000 张内部验证图。数据分片、预处理、样本顺序、批量、种子、轮次及末轮统计口径均与 LP 一致。优化器为 AdamW，权重衰减为 0.01，分类头学习率为 1e-3。

| 方法 | 除分类头外更新的参数 | 对应学习率 | 总可训练参数 |
| --- | --- | ---: | ---: |
| PT | 3 个浅层提示 token | 1e-3 | 156,104 |
| LoRA | 所有层 Q、V 的低秩矩阵，r=α=4 | 1e-4 | 301,256 |
| SFT | 全部骨干参数 | 1e-5 | 85,952,456 |

在激活 `selma-plus` 的服务器仓库根目录运行。用可用的 GPU 编号替换示例中的 0。队列只按所选卡数分配任务，不会检测其他进程是否正在占用这些卡。

```bash
# 单卡依次运行 PT、LoRA、SFT，每组 3 个种子，每种子 5 轮
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_tiny_baselines.sh run
# 另一终端查看进度和验证结果
bash s-vit/fot_transfer/run_tiny_baselines.sh status
```

需要选择任务时可在模式后追加组名，如 `run pt lora`。多卡时每张卡同时运行一组，完成后接续下一组。可用 `smoke` 单独自检两步，或用 `pilot` 跑首个种子的前 1,200 步，随后 `run` 从最近保存的验证点继续。不要在两个终端同时运行同一组。训练 BS 固定为 4，可通过 `TINY_EVAL_BATCH` 在首次启动前调整验证批量，默认为 16，续跑时保持一致。

默认输出根目录为 `~/home/tmp/vitb16-tiny-imagenet-baselines-v1/`，可用 `TINY_BASELINES_OUT` 指定新目录。日志位于 `logs/<组名>-<模式>.log`。正式报告和检查点位于 `original-vit-b16/{pt,lora-adamw,sft}-v1/`，每个种子保留一个检查点，SFT 包含全模型和 AdamW 状态。可通过 `VIT21K_CHECKPOINT` 指定预训练权重。数据位置和划分文件沿用下文的 `TINY_IMAGENET_ROOT` 和 `G2_TINY_SPLITS`。

## G2 骨干上的大批量 MeZO

沿用 G2 ViT-B/16 在 CIFAR-100 上的大批量 MeZO 配置。默认运行 A、C、D 三组，另保留 B 作为 ZO-SFT 学习率对照。所有组都从全零的 768→200 分类头开始，分类头与表中参数使用同一个方向的双边差分联合更新，扰动尺度为 0.001。每步对同一批图像使用相同的随机裁剪，正负扰动各前向一次。

| 组别 | 方法 | 与分类头共同更新的参数 | 学习率 |
| --- | --- | --- | ---: |
| A | ZO-SFT | 全部骨干参数 | 1e-5 |
| B（可选） | ZO-SFT | 全部骨干参数 | 1e-4 |
| C | ZO-PT | 3 个浅层提示 token | 1e-4 |
| D | ZO-LoRA | 所有层 Q、V 的低秩矩阵，r=α=4 | 1e-4 |

三种 MeZO 方法与 LP 共用 G2 学生权重，与 LP 及一阶基线共用 80,000 张训练图和 10,000 张内部验证图，路径设置见下文。训练时将 64×64 的 RGB 图像随机裁剪后缩放至 224×224，面积比例为 0.05 至 1，宽高比为 3/4 至 4/3。验证时直接缩放整图。各组按种子、数据方和样本出现次序确定裁剪，断点续跑保持一致。

在服务器仓库根目录运行。按可用卡号设置 `CUDA_VISIBLE_DEVICES`，少于三张卡时自动排队。

```bash
runner=s-vit/fot_transfer/run_g2_tiny_imagenet_mezo.sh
CUDA_VISIBLE_DEVICES=0,1,2 bash "$runner" run
bash "$runner" status
```

可直接 `run`，按种子 20261107 每组跑 20,000 步。三个训练分片轮流取批，分片末尾不足一批时从下一次打乱的序列补齐。BS=256，每组累计处理 5,120,000 张次，约相当于 64 轮，共 40,000 次训练批前向。验证前向另计。请单独标注这一预算，原始模型基线和 LP 使用 BS=4、5 轮。

- `smoke` 单独自检两步，每类取一张验证图。`pilot` 跑前 5,000 步，之后用 `run` 续跑。
- `run B` 和 `status B` 可单独运行和查看第二个学习率。需要四组一起运行时显式指定 `run A B C D`，用 `status A B C D` 查看。
- `confirm A C D` 将指定组补至三个种子，另两个种子为 20261108、20261109。已完成的种子自动跳过，末步报告均值和样本标准差。单种子结果仅供初步比较。
- 默认输出目录为 `~/home/tmp/g2-vitb16-tiny-imagenet-mezo-v1/`，可用 `G2_TINY_MEZO_OUT` 修改。日志在 `logs/<组别>-<模式>.log`，正式报告在 `train/<组别>/report.json`，自检结果在 `smoke/`。中断后重复原命令，从最近一次保存的验证点恢复。

## G2 骨干上的线性探测

沿用 CIFAR 的精确交叉熵梯度和 Adam。冻结 ImageNet 特征蒸馏并经 G2 转换的骨干，缓存 FP32 CLS 特征，只训练随机初始化的 768→200 线性分类头，共 153,800 个参数。权重从标准差 0.001 的零均值正态分布采样，偏置为零。全程无提示、无骨干反向传播。

### 在服务器上启动线性探测

默认读取 `~/home/datasets/tiny-imagenet-200/wnids.txt` 和 `train/<wnid>/images/<wnid>_<编号>.JPEG`。也支持同名原始 ZIP。可用 `TINY_IMAGENET_ROOT` 指定目录或 ZIP 文件。默认学生权重和蒸馏记录位于 `~/home/tmp/hattn-b16-imagenet-subset-36-v1/train-feature/`。若设置 `HATTN_IN_OUT`，应指向该目录的上一级。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export CUDA_VISIBLE_DEVICES=0
bash s-vit/fot_transfer/run_g2_tiny_imagenet.sh exact-adam-smoke &&
bash s-vit/fot_transfer/run_g2_tiny_imagenet.sh exact-adam
```

单独检查数据可运行 `bash s-vit/fot_transfer/run_g2_tiny_imagenet.sh prepare`。两种训练命令都会自动校验数据。冒烟测试仅用 15 张训练图、每类 1 张验证图，结果隔离在 `exact-adam-smoke-v1`。显存紧张时可在训练命令后加 `--eval-batch 4`，仅调整特征提取批量。

另开终端在相同环境查看正式进度。

```bash
bash s-vit/fot_transfer/run_g2_tiny_imagenet.sh exact-adam-status
```

默认输出根目录为 `~/home/tmp/hattn-b16-feature-g2-tiny-imagenet-v1`，可用 `G2_TINY_OUT` 修改。正式结果位于 `exact-adam-v1/report.json` 和 `exact-adam-v1/summary.md`。中断后以相同配置重跑，可复用已完成的特征分片和完整轮次。请勿并发写入同一目录。

### 线性探测的评估口径

- 按 WordNet ID 排序，类内按数字编号排序。只读官方训练集，用种子 20261109 将每类 500 张图分成 400 张训练、50 张内部验证、50 张公开预留。划分保存在 `~/home/tmp/tiny-imagenet-transfer-splits-v1.json`，可用 `G2_TINY_SPLITS` 指定。公开预留图不参与训练或验证。官方验证集和测试集留存。
- 输入转 RGB，双线性缩放至 224×224，归一化到 [-1, 1]。三个训练分片分别有 26,667、26,667、26,666 张图。轮流取批，BS 为 4，保留尾批。每轮 20,001 步，学习率固定为 0.001。每个种子五轮共更新 100,005 步，累计处理 400,000 个训练样本。
- 报告初始和每轮在 10,000 张内部验证图上的 Top-1、CE 及相对初始增益。以第 5 轮三个种子 20261107、20261108、20261109 的平均 Top-1 和样本标准差为主结果。三个种子共享同一份骨干特征。此次未核查与上游 ImageNet 蒸馏图像的重叠。
- 激活范围异常单独列出。明文准确率不能证明三方定点推理的正确性。
