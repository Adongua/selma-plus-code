# G2 ViT-B/16 的三方固定批次微调诊断

先看同一批公开图像的交叉熵能否下降，以及三方结果对同配置明文的偏差。再分别计量首次骨干前向和复用特征时的单步成本。默认 BS 为 4，固定种子 20261107，学习率 0.001，随机分类头权重标准差 0.001，偏置从零开始。

## 在服务器运行

先跑 CIFAR-10 的分类头，再跑完整三方路径。任选三张空闲 GPU，每个进程使用一张。下面两个命令使用同一批公开样本、同一分类头初始化和独立的输出目录。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
export CUDA_VISIBLE_DEVICES=0,1,2
bash s-vit/fot_transfer/run_g2_mpc.sh head cifar10 --steps 6 &&
bash s-vit/fot_transfer/run_g2_mpc.sh full cifar10 --steps 6
```

另开终端，在相同目录和环境下查看进度。

```bash
bash s-vit/fot_transfer/run_g2_mpc.sh head cifar10 --status
bash s-vit/fot_transfer/run_g2_mpc.sh full cifar10 --status
```

可将数据集替换为 `cifar100` 或 `tiny-imagenet`。默认读取 `~/home/datasets` 下的原始数据、`~/home/tmp` 下已有的划分及 `hattn-b16-imagenet-subset-36-v1/train-feature` 蒸馏目录。沿用明文脚本的路径环境变量。只选已保留的 public 分片前 BS 张，不访问官方测试集或使用既有训练特征。已知 CIFAR-100、Tiny-ImageNet 部分训练样本有末层 GeLU 越界。对选中公开批次执行明文范围审计，完整三方前向也启用范围检查。失败时停止，不能外推到未检查的样本。

`G2_MPC_OUT` 默认是 `~/home/tmp/hattn-b16-g2-mpc-v1`，子目录为 `模式-数据集`。每步更新 `report.json`。已有输出目录不会覆盖，重跑请换一个 `G2_MPC_OUT`。完整前向显存不足时可加 `--encode-batch 1`，将 4 张图片依次编码，仍做一次 BS=4 分类头更新。微批计时应单独报告。默认跳过第一个更新的计时，正式统计可用 `--steps 11 --warmup 1`。

## 四种模式

| 模式 | 特征来源 | 三方执行部分 |
| --- | --- | --- |
| fixture | 小型公开 Transformer 和合成图片 | 输入、骨干、分类头和 Adam |
| synthetic | 合成 768 维特征，按数据集选择 10、100 或 200 类 | 特征分享、分类头和 Adam |
| head | P0 对公开图像明文提取 G2 CLS | 特征分享、分类头和 Adam |
| full | 三方对公开图像执行 G2 ViT-B/16 | 输入、骨干、分类头和 Adam |

前两种默认 CPU，后两种默认 CUDA，均使用本机三进程 Gloo。可用 `--device cpu` 切换。快速自检无需学生权重。

```bash
bash s-vit/fot_transfer/run_g2_mpc.sh fixture
bash s-vit/fot_transfer/run_g2_mpc.sh synthetic cifar10 --steps 3
```

## 损失与数值口径

- P0 用公开样本计算两条浮点参考曲线。在 full 模式下，P0 分享冻结模型及分类头，P1 分享图像。三方执行 Q17 骨干，在内存中保留 CLS 份额。对固定批次仅提取一次。切换到新图像时需要重新计算或读取对应的特征份额。
- 只向 P1 重构三方 logits。P1 用标签计算平均交叉熵和精确输出梯度 `(softmax(logits) - one_hot(y))/BS`，将梯度分享。三方计算 `Gᵀ[X,1]`，用 Q24 Adam 更新分类头。骨干无反向传播。实验公开每步的批均 CE、明文参考、计时及范围检查结果。仅限公开诊断数据。沿用 CrypTen 的提供方设置、实验性 carry-save 和 Ring3 实现，未验证安全性。
- Adam 的 β 为 0.9、0.999。明文准确率实验使用 ε=1e-8，低于 Q24 最小正单位。本实验用 ε=0.01，在平方根外相加，显示同 ε 的浮点 CE 和原 ε 的参考 CE。直接递推偏差校正后的一阶矩、二阶矩，新样本权重为 `(1-β)/(1-β^t)`，减少先计算 `0.001*g²` 引入的舍入损失。该设置未完成全量准确率实验。
- 第 0 步是初始 CE，第 k 步记录第 k 次更新后的 CE。末值低于初始值即标记 completed，另报实际下降步数和与同 ε 明文曲线的最大 CE 绝对差。仍需检查数值差异。固定批次的下降只能验证短程更新行为。

## 效率口径

`model_share` 和 `backbone_and_input`（或 `feature_input`）组成一次性的 `setup_total`。后续 `forward` 含分类头前向、logits 定向重构、本地 CE 和输出梯度分享。`head_gradient` 为解析线性层梯度，`optimizer` 为共享 Adam 及其数值检查。`total` 只含这三项。首次处理这批图像的开销可用 setup_total 加报告中 steps[0] 的 total 估计，不要把缓存后的单步时间当作每个新批次的完整前向时间。

时间取每步三方中最慢者，合计先按各方求和再取最大值。wall 含材料准备和同步。online estimate 扣除计量到的提供方与 Ring3 材料生成，属于估计值。通信量按 CrypTen 三方收发计数之和除以二，再加 Ring3 发送量之和。MB 按 10⁶ 字节。排除参考计算、末次评估、统计汇总和直接使用 torch.distributed 的控制消息字节。计量值不代表网卡流量或真实 LAN/WAN 测量。
