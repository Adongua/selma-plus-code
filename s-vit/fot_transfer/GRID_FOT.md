# 两次前向的 FoT 基底对照实验

目标是在相同的训练查询预算下，区分两种变化对 CIFAR-10 验证准确率的影响。一是给提示加入空间结构，二是将可训练坐标从 4 个增加到 16 个。所有组均冻结蒸馏 ViTLite 和已校准的分类头。实验使用明文参考前向，跳过官方测试集。

| 组别 | 公开基底 | 可训练坐标 | 每步训练批前向 |
|---|---|---:|---:|
| random-r4 | 原 FoT 全空间随机基底 | 4 | 2 |
| grid-r4 | 4×4 网格随机基底 | 4 | 2 |
| random-r16 | 全空间随机基底 | 16 | 2 |
| grid-r16 | 4×4 网格随机基底 | 16 | 2 |

## 在服务器上运行

沿用[已有 CIFAR-10 数据划分和分类头](README.md)。启动脚本读取 `~/home/datasets/cifar-10-python.tar.gz` 和 `~/home/tmp` 下的 `cifar10-transfer-splits-v1.json`、`hattention-distill-0.5-resume200-v1/epoch-0189.pt`、`cifar10-transfer-head-v1/head.pt`。源检查点取自仓库中的 `mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar`。程序检查归档、划分、学生和源模型是否与分类头匹配。

```bash
conda activate selma-plus
cd "$HOME/home/selma-plus-code"
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_grid_fot.sh
```

另开终端可查看进度，训练结束后用同一条命令查看汇总。

```bash
cd "$HOME/home/selma-plus-code"
bash s-vit/fot_transfer/run_grid_fot.sh status
```

进程中断后，用原参数加 `--resume`。程序会重新核对无提示基线，从上一次完整验证保存的 Adam 状态、全局步数和数据位置继续。已完成的组自动跳过。不要让两个进程同时写同一目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_grid_fot.sh --resume
```

默认输出目录为 `~/home/tmp/fot-grid-paired-v1`。可用 `GRID_OUT` 指定其他目录，查看进度和续跑时沿用该变量。需要独立短测时可运行下列命令。

```bash
GRID_OUT="$HOME/home/tmp/fot-grid-smoke-v1" CUDA_VISIBLE_DEVICES=0 \
  bash s-vit/fot_transfer/run_grid_fot.sh --steps 10 --seeds 20261107 \
    --val-samples 100 --eval-every-steps 5 --log-every 2
```

## 训练与评估口径

每个种子依次跑完四组，种子为 20261107、20261108、20261109。同种子的四组共用训练样本顺序，维度相同的组还共用每步的球面单位方向。轮换、分批及打乱沿用 `epoch_compare.epoch_batches`。同一批图像正负各算一次，批均值交叉熵之差交给 `training.core.PlainAdam`。默认训练 batch 为 4，扰动半径 0.1，学习率 0.03，Adam 的 ε 为 0.01。训练不做反向传播，不使用额外的基底校准查询。

随机组按原 `training.core.basis` 独立生成相应维度的基底。网格组生成 64 个 4×4×192 高斯模板，双线性上采样到 16×16×192，按 patch 顺序展开并做 QR 正交化，取前 4 或 16 列。基底固定，在线参数是一个坐标向量。两类组均在 patch embedding 处加提示，token 数保持 257。网格组的 4 维空间包含在同种子的 16 维空间中，原随机基底按原函数分别采样，两个维度不保证嵌套。

- 每组每种子训练 1,200 步，见过 4,800 张训练图，计 2,400 次训练批前向。12 次完整运行共计 28,800 次训练批前向。
- 先计算一次无提示基线。每组在第 300、600、900、1,200 步用未扰动的当前提示验证 5,000 张图。默认验证 batch 为 16，完整运行共 49 次验证，另计 15,337 次验证批前向。若只需要末步，可在启动时传入 `--eval-every-steps 1200`，中途将没有可用的组内恢复点。
- 每 50 步记录训练进度。训练 CE 是两侧扰动损失均值按样本数累计，模型选择看无扰动验证指标。判断效果使用各组固定末步，不跨种子挑选最高分。
- 报告中 `report.json` 记录逐次验证、校验值和数值范围，`metrics.csv` 在全部组结束后生成。每个验证点的 `<seed>/<方法>/step-XXXXXX.pt` 保存坐标、Adam 矩、步数及基底摘要。恢复时重建公开基底并校验摘要。
- 沿用头文件记录的明文 GeLU 越界策略。报告单列无提示的范围记录，各组的范围记录累计该组训练及验证。若系数或坐标超过原契约，当前组会标为 `range_failure`，继续其余组并在最后返回非零退出码。不完整的组不参加跨种子平均。

## 怎么看结果

先看 `grid-r16` 相对 `random-r4` 的三组配对变化，再看它相对 `random-r16` 的变化。前者衡量整个改动，后者控制了可训练参数量。用 `random-r16` 对比 `random-r4` 检查扩维本身的影响。汇总中 Top-1 给出均值和跨种子样本标准差，差值按百分点报告。单个种子上涨或交叉熵下降都不足以证明准确率稳定提高。

如果完整验证集上的配对结果支持改进，再做更长预算和三方定点实测。当前结果不包含 Q17/Q24 精度、秘密 Adam 耗时或通信量。

## 本地回归测试

```bash
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
python -m unittest -v fot_transfer.test_grid_fot training.tests.test_core fot_transfer.test_transfer
```
