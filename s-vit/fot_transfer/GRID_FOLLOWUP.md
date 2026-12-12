# 两次前向 FoT 的幅度与更新实验

本轮用[已完成的四组实验](GRID_FOT.md)作为对照。实验读取原始报告、快照和相同的 CIFAR-10 归档、划分、学生、分类头。冻结骨干和头，只评估验证集，不加载官方测试集。所有新增训练都从零提示开始，保持同一数据顺序，每步正负各一次批前向。验证额外计费。

## 先做幅度诊断

在服务器执行下列命令。默认输入为 `$HOME/home/tmp/fot-grid-paired-v1`，新输出为相邻的 `fot-grid-paired-v1-followup` 目录，每个阶段单独保存。可以通过 `GRID_OUT` 和 `FOLLOWUP_OUT` 分别改路径。保留原实验的模型路径和环境，报告中的相对路径按当前工作目录解析。

```bash
conda activate selma-plus
cd "$HOME/home/selma-plus-code"
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh scale
```

在 `grid-r16` 和 `random-r16` 的每个种子上固定末步提示方向，比较以下几种幅度。

| 记录 | 含义 |
|---|---|
| 无提示 | 重新计算并校验无提示验证结果 |
| early | 读取该种子首个验证点的原提示结果，默认第 300 步 |
| 1.00 | 重新计算末步原提示，默认第 1,200 步，核对正确数、交叉熵及翻转计数 |
| 0.25、0.50、0.75 | 将末步提示整体缩放到相应倍率 |
| early-rms | 将末步提示缩放到同一种子早期提示的 RMS，保留末步方向 |

主对照是末步的 1.00 倍。每个倍率的配对差按原报告种子顺序输出。应同时看三种子的差异和均值。所有模板都正交，提示 RMS 等于坐标二范数除以提示元素数的平方根。相同 RMS 下比较早期和末步方向，可以减少幅度差异造成的混淆。报告另存两个坐标向量的余弦值。

如果缩小倍率后大部分种子的 CE、Top-1 同时改善，优先控制更新幅度。如果缩放后仍不及同幅度的早期提示，下一步重点看方向估计。事后缩放与训练时降低学习率的轨迹不同，需再验证。原始三种子设置共新增 31 次全验证集评估，其中包括一次无提示评估，训练查询为零。

## 单独比较学习率

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh lr
```

使用同一组 `grid-r16` 基底和整批共享方向。复用原报告中固定学习率 0.03 的全部验证点，其余四种配置各跑原报告指定的步数和种子。固定学习率为 0.01、0.003，余弦衰减的初始学习率为 0.03、0.01。第 t 次更新的衰减因子为 `(1 + cos(pi * (t-1) / T)) / 2`，t 从 1 开始。此阶段不加权重衰减。默认新增 12 次训练，共 28,800 次训练批前向。

优先比较固定 1,200 步下的平均验证 Top-1、逐种子变化和 CE。查看 `lr/curves.csv`，检查早期增益能否保持。后续对照固定同一学习率策略，可以从 `fixed-0.03`、`fixed-0.01`、`fixed-0.003`、`cosine-0.03`、`cosine-0.01` 中选择。使用非默认策略时程序校验并复用同一输出根目录中已完成的 `lr` 报告。

## 再分别检查方向、分块和衰减

以下三条命令独立运行，互不叠加改动。示例保持原固定 0.03 策略。若上一阶段选择了其他策略，三条命令共用改过的 `POLICY`。

```bash
POLICY=fixed-0.03
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh directions --policy "$POLICY"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh blocks --policy "$POLICY"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh decay --policy "$POLICY"
```

- `directions` 比较同一批内逐样本独立方向、逐样本正交方向和原共享方向。每张图的正负扰动方向相同，中心提示相同。对第 i 张图计算 `c_i = r (CE_i+ − CE_i−) / (2σ)`，将 `c_i u_i` 按实际批大小取均值后执行一次 Adam 更新。二阶矩使用该均值向量的逐元素平方。正交模式要求批大小不超过 16。逐样本的系数上限 8 作用于每个样本，共享模式的上限作用于整批系数，报告的两个最大值需分别解读。
- `blocks` 使用同一网格基底的全部 64 列，前 16 列与对照相同。每步轮换一个 16 维块，每块单独记更新次数，按全局步数调学习率。每次预测都叠加全部 64 个坐标的贡献。非活跃块的参数和 Adam 两个矩均不变。默认 1,200 步每块更新 300 次。
- `decay` 保持共享方向和 16 维，分别测试解耦参数衰减 0.01 和 0.1。每步先将坐标乘以 `1 − lr * decay`，再减去 Adam 更新量。此为独立消融。

## 查看与恢复

```bash
bash s-vit/fot_transfer/run_fot_followup.sh scale --status
bash s-vit/fot_transfer/run_fot_followup.sh lr --status
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_fot_followup.sh lr --resume
```

中断后在原命令末尾加 `--resume`，使用相同路径及策略。恢复前会重新检查输入校验值和无提示结果。诊断跳过已完成的倍率，训练从最近一次完整验证的快照恢复。每个输出目录同时只运行一个进程。若出现系数、坐标或前向范围错误，训练报告列出对应组并排除未完成的配对。改变配置时用新的输出目录。

- `report.json` 保存原面板摘要、验证记录、范围审计、每个验证点的快照路径、配对变化和失败原因。
- `metrics.csv` 保存各组各种子的末步或缩放记录。复用的结果不增加训练查询。无提示验证在报告中单列。
- `curves.csv` 按验证步数汇总同一组完整种子的均值。训练查询列表示达到该检查点所用的训练预算，包含复用对照原本的训练预算。幅度诊断无需训练，因此没有此表。
- 明文中的 GeLU 越界沿用原分类头策略，记录越界不代表三方定点正确性已得到验证。逐样本共享需要重新设计损失差信息接口和二阶矩计算，不能直接将单标量的可信辅助方权限扩大。64 维分块仍有完整的提示投影成本。所有阶段均未执行 MPC。

## 测试

```bash
export PYTHONPATH="$PWD/s-vit:$PWD/CrypTen-main/benchmarks"
python -m unittest -v fot_transfer.test_grid_followup fot_transfer.test_grid_fot \
  training.tests.test_core fot_transfer.test_transfer fot_transfer.test_paper_fot
```
