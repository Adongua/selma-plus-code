# 固定 4,800 步的分块 FoT 维度对照

这组明文实验比较扩大提示空间对 CIFAR-10 验证准确率和交叉熵的影响。冻结 ViT 和分类头，每批共享一个随机方向，正负扰动使用同一批图像。训练过程中不计算反向梯度，不加载官方测试集。

| 组别 | 总维度 | 每步活跃维度 | 块数 | 每块更新次数 | 数据来源 |
|---|---:|---:|---:|---:|---|
| fixed-0.01 | 16 | 16 | 1 | 4,800 | 复用 extend-4800 |
| cyclic-64 | 64 | 16 | 4 | 1,200 | 复用 extend-4800，主对照 |
| cyclic-128 | 128 | 16 | 8 | 600 | 零提示起训 |
| cyclic-256 | 256 | 16 | 16 | 300 | 零提示起训 |

## 服务器启动

沿用 [grid 对照实验](GRID_FOT.md)、[分块实验](GRID_FOLLOWUP.md)和 `grid_extend` 的数据、模型、环境与输出目录。先确认之前的 `extend-4800` 已完成。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_grid_width.sh
```

启动时自动核验输入。单独使用 `--check` 可预检数据、模型、无提示验证结果、对照快照及基底，会执行无提示验证，不会训练或创建实验目录。正常启动无需另跑预检。

```bash
# 另一个终端查看进度或最终结果
bash s-vit/fot_transfer/run_grid_width.sh --status

# 进程中断后从最近一个已保存的验证点恢复
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_grid_width.sh --resume
```

同一个输出目录同时运行一个训练进程。中断后可能重算上次保存点之后的部分批次。报告的训练查询数按完整训练轨迹计，验证前向另计。

## 配对条件

- 原始报告默认为 `$HOME/home/tmp/fot-grid-paired-v1/report.json`。环境变量 `GRID_OUT` 可指定其他原始面板目录，`FOLLOWUP_OUT` 默认是其路径后加 `-followup`。输入报告和终点快照来自 `$FOLLOWUP_OUT/extend-4800/`，新结果保存到 `$FOLLOWUP_OUT/width-4800/`。使用自定义路径时，查看状态和恢复训练都要沿用这些路径。
- 原面板提供三个种子 20261107、20261108、20261109、每批 4 张图、扰动半径 0.1、Adam 稳定常量 0.01、每 300 步验证 5,000 张图。两组新实验都使用固定学习率 0.01，复用每个种子的样本顺序和逐步 16 维单位向量。每组每种子 9,600 次训练批前向，两组共新增 57,600 次。验证批量为 16 时，每次验证 313 批，96 次新验证和一次无提示核验共 30,361 批。
- 前 64 列直接取原网格基底。新增模板来自单独的公开随机数流，按每次 64 列生成 4×4 模板，双线性插值到 patch 网格，先消除已生成方向上的投影，再用 QR 正交化。128 维基底直接取 256 维基底的前 128 列。每个种子保存基底哈希和最大正交误差。输入快照用于核验和汇总对照，新组不加载旧组的提示或 Adam 状态。
- 第 t 步更新第 `(t-1) % 块数` 块，偏差校正使用该块自己的计数。两次前向均叠加完整提示。估计系数为 `16 × (CE+ − CE−) / (2σ)`。总参数和完整投影成本随维度变化，实际三方开销需要另测。

## 结果解读

主指标使用第 4,800 步各组的三种子验证 Top-1 均值、相对 64 维组的逐种子差值，以及相同验证点的交叉熵。最高平均验证 Top-1 是辅助观察值，先在同一步平均所有种子，再按准确率、较低交叉熵和较早步数选点。不会逐种子挑选最优步后取平均。

- `report.json` 保存 `summary`、`validation_peaks`、`traces`、`basis_checks`、范围记录及失败原因。
- `curves.csv` 给出逐验证点均值和配对差。训练查询列包括旧对照当时使用的查询。
- `metrics.csv` 给出逐种子末步结果及新增查询，复用组新增查询为零。

数值检查沿用原实验配置。发生 `range_failure` 时，失败组的种子和步数写入报告，未完成所有种子的方案不进入配对汇总。明文结果不代表三方定点数值和安全性已通过验证。

本地离线测试可运行以下命令。

```bash
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
python -m unittest -v fot_transfer.test_grid_width fot_transfer.test_grid_followup fot_transfer.test_grid_fot
```
