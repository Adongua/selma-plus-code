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

## G2 骨干上的线性探测

沿用 CIFAR 的精确交叉熵梯度和 Adam。冻结 ImageNet 特征蒸馏并经 G2 转换的骨干，缓存 FP32 CLS 特征，只训练随机初始化的 768→200 线性分类头，共 153,800 个参数。权重从标准差 0.001 的零均值正态分布采样，偏置为零。全程无提示、无骨干反向传播。

## 在服务器上启动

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

## 评估口径

- 按 WordNet ID 排序，类内按数字编号排序。只读官方训练集，用种子 20261109 将每类 500 张图分成 400 张训练、50 张内部验证、50 张公开预留。划分保存在 `~/home/tmp/tiny-imagenet-transfer-splits-v1.json`，可用 `G2_TINY_SPLITS` 指定。公开预留图不参与训练或验证。官方验证集和测试集留存。
- 输入转 RGB，双线性缩放至 224×224，归一化到 [-1, 1]。三个训练分片分别有 26,667、26,667、26,666 张图。轮流取批，BS 为 4，保留尾批。每轮 20,001 步，学习率固定为 0.001。每个种子五轮共更新 100,005 步，累计处理 400,000 个训练样本。
- 报告初始和每轮在 10,000 张内部验证图上的 Top-1、CE 及相对初始增益。以第 5 轮三个种子 20261107、20261108、20261109 的平均 Top-1 和样本标准差为主结果。三个种子共享同一份骨干特征。此次未核查与上游 ImageNet 蒸馏图像的重叠。
- 激活范围异常单独列出。明文准确率不能证明三方定点推理的正确性。
