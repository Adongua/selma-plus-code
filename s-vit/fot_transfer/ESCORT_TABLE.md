# ViT-B/16 在 Tiny-ImageNet 上的三方微调开销

在一台机器上启动三个 Gloo 进程，各用一张 GPU。使用 Tiny-ImageNet 训练划分中 public 的前 4 张图，输入为 224×224，分类头为 768→200。每次新建进程组，恢复相同的模型初始化、公开批次和种子 20261107，执行一次更新。无预热，无更新后评估。每种配置独立测三次，按列取算术平均。三次反映运行开销的波动，不能用于估计跨种子的准确率差异。

## 启动

在 cx-1 的独立 tmux 窗口中运行。示例选择 GPU 0、2、3，运行前按机器实际情况调整，后续分批运行保持同一顺序。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
nvidia-smi
CUDA_VISIBLE_DEVICES=0,2,3 bash s-vit/fot_transfer/run_escort_table.sh run --wait-free
```

`--wait-free` 在每次测量前按 PCI 总线顺序检查三张指定的卡。每 30 秒采样一次，连续三次每卡至少空闲 75 GiB、利用率不超过 5% 时开始。这个可选阈值针对已有的 80 GiB A100 实验。它不会预留显卡，也无法阻止其他任务稍后启动。确认三卡空闲后可省略此参数。正式比较应避免同期运行其他高负载任务。

在相同仓库和环境下，另开终端查看进度和表格。

```bash
bash s-vit/fot_transfer/run_escort_table.sh status
```

默认目录为 `$HOME/home/tmp/escort-b16-tiny-step-v1`。结果包括 `table.md`、`table-q8.tex`、`table-q16.tex` 和每次独立测量的 `<配置>/<次数>/report.json`。LaTeX 表使用 booktabs。某行收齐三次结果后才显示均值，未完成显示 `--`。JSON 中保留各阶段的实际耗时、总通信量和在线估计值。使用 `ESCORT_TABLE_OUT` 指定其他目录时，启动、续跑和查状态需使用同一目录。

## 分批运行

### 分阶段估算

在 `run` 或 `status` 后加入 `--estimate`。结果写入原输出目录下的 `estimated/`，与完整实测分开。SFT、PT 和 LP 每次仍完整测量一个更新。ZO 每个 q 和每次重复分别测量一次未扰动前向、一次扰动前向，以及其余方向的生成和施加开销。按 q 倍计算扰动前向，优化器完整执行一次。优化器采用公开的合成损失差来构造系数，所得更新不表示真实训练步骤。输入分享只计一次。此表为分阶段估算，不是完整单步实测。

```bash
CUDA_VISIBLE_DEVICES=0,2,3 bash s-vit/fot_transfer/run_escort_table.sh run --estimate --wait-free
bash s-vit/fot_transfer/run_escort_table.sh status --estimate
```

三种 ZO 方法、两个 q、三次重复共测量 36 次 G2 前向，另有 LP 的三次前向。以此前每次约 2,371 秒粗估，G2 前向合计约 25.7 小时，另外还有基线、优化器和加载时间。不同方向和运行条件的时间差不会由单次扰动前向的倍乘反映。

下列命令可以按需选用。脚本会跳过已完成的测量。同一输出目录只允许一个运行队列。中断后先看状态，确认旧进程已退出，再用 `--retry` 保存未完成目录并从头重测受影响的那一次。

```bash
export CUDA_VISIBLE_DEVICES=0,2,3
bash s-vit/fot_transfer/run_escort_table.sh run lp pt sft --wait-free
bash s-vit/fot_transfer/run_escort_table.sh run zo-sft zo-pt zo-lora --q 8 --wait-free
bash s-vit/fot_transfer/run_escort_table.sh run zo-pt --q 16 --repeat 1 --wait-free
bash s-vit/fot_transfer/run_escort_table.sh run --retry --wait-free
```

可用 `bash s-vit/fot_transfer/run_escort_table.sh smoke` 在 CPU 小模型上各测一次，结果单独写入 `smoke/`。正式任务沿用 `VIT21K_BASE`、`TINY_IMAGENET_ROOT`、`G2_TINY_SPLITS`、`VIT21K_CHECKPOINT` 和 `HATTN_IN_OUT` 的路径约定，见 [三方前向对照](MPC_FORWARD.md)。

## 表格口径

| Method | 可训练参数 | 单步前向 | 更新方式 |
| --- | ---: | --- | --- |
| SFT | 85,952,456 | 标准模型 1 次 | 全参数反向传播和分块 Adam |
| Prompt Tuning | 156,104 | 标准模型 1 次 | 3 个浅层提示 token 和分类头，反向传播和 Adam |
| ESCORT (ZO-SFT) | 85,952,456 | G2 模型 q+1 次 | 全参数 ZO-Muon |
| ESCORT (ZO-PT) | 156,104 | G2 模型 q+1 次 | 3 个浅层提示 token 和分类头，ZO-Muon |
| ESCORT (ZO-LoRA) | 301,256 | G2 模型 q+1 次 | 每层 Q、V 的 A、B 矩阵及分类头，LoRA 秩和 α 均为 4，ZO-Muon |
| ESCORT (LP) | 153,800 | G2 模型 1 次 | 线性分类头解析梯度和 Adam |

q=8 与 q=16 各出一张表，共用 SFT、PT 和 LP 三组测量。总计 9 种配置、27 次首步更新，共执行 237 次 G2 前向和 6 次标准模型前向。按此前单次 G2 纯前向实际用时 2,371 秒估算，仅这 237 次就约需 156 小时。该估算只供排期，表格全部使用各次实测。

- Forward 计入图像分享、模型前向、向 P1 定向恢复 logits 和本地损失。SFT、PT、LP 在此阶段还分享输出梯度。ZO 每步只分享一次图像，计算一次未扰动损失和 q 次单边扰动损失，包含生成公开方向和施加扰动。LP 从未缓存的图像开始。
- Backward 计入 SFT、PT 的真实反向传播，LP 的分类头梯度，三种 ZO 为零。
- Optimizer 计入实际参数更新。标准模型为 Google ViT-B/16 ImageNet-21K，Q20。SFT、PT 和 LP 沿用开销基准的 Q24 Adam，学习率 0.001，ε 为 0.01，分块上限为 2,097,152。PT 与明文准确率实验使用相同的提示布局。旧表中的 196 个加性提示、冻结分类头的 PT 口径不同。
- G2 骨干 Q17，分类头 Q24。沿用纯前向对照的 core 设置，关闭额外逐层范围检查。ZO 使用全零分类头，SFT、PT、LP 使用标准差 0.001 的随机头。ZO 的投影秩上限为 64，扰动 0.001。P1 用本批标签和定向输出计算差分系数，结合公开随机方向在本地算出各矩阵低维估计的 Frobenius 范数，分享归一化后的系数。三方在份额上合成低维矩阵、做五轮 Newton–Schulz 迭代并投影更新，矩阵学习率 0.01。一维向量直接用未归一化的平均差分系数做零阶 SGD，学习率 0.0001。计入系数计算、分享及份额运算。公开扰动使用 CPU 随机流，优化器使用定点运算，与明文 CUDA 和 BF16 实现存在数值差异。
- Total 按每方先合计各阶段再取三方最大时间，最后对三次结果取均值。通信量按 CrypTen 收发计数之和除以二，加上 Ring3 发送量。表格扣除计量到的预处理开销，GB 为十进制。模型分享、数据加载、进程初始化、报告汇总和额外控制消息字节不计入。单机在线估计不代表真实 LAN 实测。
- 仅用于公开批次开销诊断。已有标准模型前向出现过异常 CE，原有基线也出现过 Adam 范围检查失败。报告列出各次初始公开批 CE 和 Adam 检查失败数，CE 大于 20 时额外标记以便排查。测完不能据此断言数值正确、训练收敛或协议安全。
