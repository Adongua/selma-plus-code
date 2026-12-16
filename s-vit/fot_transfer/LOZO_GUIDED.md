# Guided LOZO 全参数训练

检验[冻结点诊断](LOZO_GUIDANCE.md)中混合方向的单步跨批次收益能否转化为 CIFAR-10 验证准确率提升。训练入口为 `lozo-guided`。每个种子从原始蒸馏 ViT 和初始分类头出发，不加载诊断点或 Momentum 训练后的模型。

## 服务器运行

复用 `lozo-sigma-batch` 报告中 `s0.002-b4` 的三条原 LOZO 轨迹，保留原报告。脚本核对输入哈希、初始预测与 CE、种子顺序、预算、学习率和验证批次设置。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export FULL_ZO_OUT="$HOME/home/tmp/lozo-guided-v1"
export LOZO_SIGMA_BATCH_DIR="$HOME/home/tmp/lozo-sigma-batch-v1/lozo-sigma-batch"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-guided
```

在另一个终端查看进度与结果。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
FULL_ZO_OUT="$HOME/home/tmp/lozo-guided-v1" \
bash s-vit/fot_transfer/run_full_zo.sh status lozo-guided
```

报告位于 `$FULL_ZO_OUT/lozo-guided/report.json`。中断后使用原启动命令并在末尾加 `--resume`。程序核验设置和快照，从最近保存的验证点恢复权重、历史因子及累计统计，重算未保存的步骤。若某个种子数值越界导致训练失败，保留错误记录，不在缺失种子的情况下选优。

## 固定设置

- 全参数明文训练，三个种子为 20261108、20261109、20261110。每步同批次正负扰动各一次，BS 为 4，秩为 4，扰动尺度为 0.002。初始学习率为 1e-6，保持原 10,002 步余弦调度，在第 4,800 步停止。
- 每个种子训练 19,200 个样本，9,600 次训练批前向。共新增 28,800 次训练批前向。每 1,200 步评估固定训练子集 256 张和验证集 5,000 张，评估开销另计。无反向传播，不访问官方测试集。
- 以第 4,800 步三种子平均验证 Top-1 为主指标，打平时取平均 CE 更低的组。逐种子比较同一步的差值。Top-1 差为正代表提升，CE 差为负代表下降。另记录位移、更新幅度、引导步数和 GeLU 越界情况。

## 方向和更新

沿用原 LOZO 的随机因子 $U_t$ 与当前基底 $V$。对矩阵定义 $Z_t=U_t V^\top$、$H_{t-1}=M_{t-1}V^\top$，向量直接使用对应因子。先用全模型 L2 范数将历史方向与本步随机方向匹配。固定 $\alpha=0.5$，计算

$$
a_t=\|Z_t\|_2/\|H_{t-1}\|_2,\quad
P_t=\sqrt{1-\alpha^2}Z_t+\alpha a_tH_{t-1},\quad
b_t=\|Z_t\|_2/\|P_t\|_2,\quad D_t=b_tP_t.
$$

相同的混合系数作用在因子上，得到 $\widetilde U_t=b_t(\sqrt{1-\alpha^2}U_t+\alpha a_t M_{t-1})$。沿 $D_t$ 探测，权重直接使用当前差分估计，历史因子供下一步使用。

$$
c_t=\frac{L(W_t+\sigma D_t)-L(W_t-\sigma D_t)}{2\sigma r},\quad
W_{t+1}=W_t-\eta_t c_t D_t,\quad
M_t=0.9 M_{t-1}+0.1 c_t\widetilde U_t.
$$

第 1 步及第 100、200 等整百步先重置历史。重置步或历史范数为零时使用 $D_t=Z_t$、$\widetilde U_t=U_t$。正常情况下每个种子有 4,751 个引导步，其余 49 步均沿随机方向更新。

冻结点诊断中的历史来自原 Momentum 轨迹。连续训练使用自身混合方向的估计维护历史，需检查多步累积后的效果。混合改变方向分布，等范数不保证无偏。当前实现用于明文准确率验证，历史含有损失信息，后续安全实现需要保护历史状态、归一化系数及混合方向。
