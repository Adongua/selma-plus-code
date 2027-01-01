# Tiny-ImageNet 三方单次前向对照

用三张可见的 GPU，按顺序执行各组。每组启动新的三进程 Gloo 作业，只跑一个批次，无预热。默认只测 ViT-B/16，把 `b16` 换成 `vitlite` 可单独测旧的 9 层模型，`both` 表示依次测两个模型。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/fot_transfer/run_mpc_forward.sh run both
bash s-vit/fot_transfer/run_mpc_forward.sh status both
```

第三个参数可单独指定 `core`、`original` 或 `checked`，默认依次执行这三组。优先查看 ViT-B/16 的纯前向可先执行 `run b16 core`。后续 `run both` 跳过已完成的组。各组输出保存在 `~/home/tmp/mpc-forward-tiny-v1/<模型>/<组>/report.json`，与微调报告分开。正在执行或失败的目录均不覆盖。若需复测，运行与查看时请使用同一新的 `MPC_FORWARD_OUT`。CPU 流程测试使用 `bash s-vit/fot_transfer/run_mpc_forward.sh smoke`，无须服务器权重。

## 实验设置

使用现有 Tiny-ImageNet 训练划分中 public 的前 4 张图。ViT-B/16 使用 224×224，ViTLite 使用 64×64。沿用 `VIT21K_BASE`、`TINY_IMAGENET_ROOT`、`G2_TINY_SPLITS`、`VIT21K_CHECKPOINT`、`HATTN_IN_OUT`、`VITLITE_CHECKPOINT`、`VITLITE_STUDENT` 的既有默认路径。模型分享在计时前完成，同一模型的分类头按 20261107 初始化。

| 组 | 模型与精度 | 额外逐层范围检查 |
| --- | --- | --- |
| core | 异构注意力学生，Q17 骨干，Q24 分类头 | 关 |
| original | 标准 Softmax，Q20，CrypTen LayerNorm 和 erf GeLU | 无 |
| checked | 与 core 相同的权重及计算 | 开 |

原始 ViT-B/16 采用 Google ImageNet-21K 权重，原始 ViTLite 沿用旧开销实验的随机初始化。优化组使用各自蒸馏权重和分布式 Ring3 材料生成。仅 core 与 checked 之间控制了除范围检查外的模型和精度。范围检查开关仅用于这项公开成本诊断，原有训练和完整三方诊断保持原设置。若检查失败，报告保留失败状态。

## 统计说明

- input 统计 P1 分享图像，model 统计一次完整骨干及分类头，output 统计只向 P1 恢复 logits。CE 在计时后计算。所有组关闭自动微分，不复用特征，不分享输出梯度，不执行反向传播和优化器。
- total 按各方先合计再取最大值。在线时间在每方扣除计量到的预处理时间后取最大值。通信量为三方协议载荷估计，CrypTen 收发计数和除以二再加 Ring3 发送量，扣除预处理，单位为十进制 GB。单机模拟结果不等于独立 LAN 重放。
- checks_in_model 已包含在 checked 的 model 和 total 中。用它核对两组的通信差，不能从三方最大值直接相减推算纯前向时间。加速比使用新测的 original 与 core 或 checked 的 total。每组只有一次观测，建议在相同、空闲的 GPU 上连续运行。
- 此基准只报告执行成本。单批 CE、开关检查的计量差均不证明模型精度、数值正确性或协议安全性。
