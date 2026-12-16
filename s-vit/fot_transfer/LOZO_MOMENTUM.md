# CIFAR-10 全参数 LOZO 动量实验

检验在同一投影基底内平滑历次更新，能否改善固定查询预算下的验证 Top-1 和交叉熵。比较原 LOZO（`full`）、Momentum 和 Nesterov。训练在明文下运行，冻结点梯度诊断与训练分开。整个训练过程不使用反向传播或官方测试集。

## 服务器运行

复用已完成的 `lozo-sigma-batch` 报告中的 `s0.002-b4` 三条轨迹。脚本核对输入哈希、初始验证预测、种子、步数、余弦周期、每个评估点的查询与样本数。新方法都从微调前的同一组权重开始。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export FULL_ZO_OUT="$HOME/home/tmp/lozo-momentum-v1"
export LOZO_SIGMA_BATCH_DIR="$HOME/home/tmp/lozo-sigma-batch-v1/lozo-sigma-batch"
CUDA_VISIBLE_DEVICES=0 bash s-vit/fot_transfer/run_full_zo.sh lozo-momentum
```

另开终端查看进度。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
export FULL_ZO_OUT="$HOME/home/tmp/lozo-momentum-v1"
bash s-vit/fot_transfer/run_full_zo.sh status lozo-momentum
```

中断时在原启动命令末尾加 `--resume`。程序跳过已完成的组，从最近的验证快照恢复权重、动量和累计统计，重算尚未保存的步。报告位于 `$FULL_ZO_OUT/lozo-momentum/report.json`。数值失败的组会保留错误和最后一次成功验证的信息，缺少配对结果时不选优。

## 对照与更新

每组固定种子 20261108、20261109、20261110，沿用同一批次顺序、随机方向、学习率和初始分类头。每个种子执行 4,800 步，BS 为 4，训练样本共 19,200 张，训练批前向 9,600 次。两个新方法合计 57,600 次训练批前向。每 1,200 步另评估固定训练子集 256 张和验证集 5,000 张，评估开销单独计数。初始学习率为 1e-6，沿用 10,002 步的余弦周期，在第 4,800 步停止。

对每个矩阵按首维展平，使用 $r=4$、$\sigma=0.002$ 和 $Z_t=U_t V^\top$。在第 1、100、200 步等时点重采样 $V$，在探测前将所有动量清零。固定 $\beta=0.9$，不做偏差校正。Momentum 以 $W_t$ 为中心，Nesterov 以前瞻位置 $W_t-\eta_t\beta M_{t-1}V^\top$ 为中心。

同一批样本在中心两侧 $\pm\sigma Z_t$ 上各前向一次，整网共享一个差分系数。两种方法都从原位置 $W_t$ 更新，前瞻位移不再叠加。

$$
c_t=\frac{L_t^+-L_t^-}{2\sigma r},\qquad
M_t=\beta M_{t-1}+(1-\beta)c_t U_t,\qquad
W_{t+1}=W_t-\eta_t M_t V^\top.
$$

向量直接保留原形状，使用相同的 $c_t$ 和重置规则。快照保存低秩动量和基底刷新步，基底由种子及刷新步再生。当前 ViTLite 仍更新 2,729,290 个参数，动量缓冲区有 63,610 个元素。该计数不包含模型权重、方向、投影基底和前向临时张量，不能据此推算 MPC 加速比。

## 如何判断

- 主指标为固定末步的三种子平均验证 Top-1，打平时取更低的平均 CE。报告同时展示样本标准差、逐种子相对原 LOZO 的百分点差和验证曲线。检查改善是否跨种子一致。
- 净位移为各次训练末步相对初始权重的全模型 L2 距离，再跨种子平均。旧报告未记录逐步路径长度，三组可直接比较净位移。
- 新方法额外记录实际步长 $\|W_{t+1}-W_t\|_2$ 及同一探测点的未平滑步长 $\eta_t|c_t|\|Z_t\|_2$。累计长度比取所有步和种子的实际长度之和除以未平滑长度之和。这个分母取自当前动量轨迹，无法还原原 LOZO 的独立训练轨迹。
- 维持相同学习率会让平滑改变实际步长，不能由准确率变化单独断言方差下降。检查 GeLU 越界计数与最大绝对值，明文表现和 MPC 数值可用性需分别验证。
