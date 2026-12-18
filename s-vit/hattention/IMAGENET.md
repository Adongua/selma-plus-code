# ViT-B/16 在 ImageNet-1K 上搜索和蒸馏异构注意力

## 直接使用已下载的图片，每类取 36 张

如果 `subset-download` 已在全部 1,000 个类别中各保存至少 36 张图，可以停止下载。保留原数据目录和 `subset-download.json`，为清单和训练结果另设目录。每次换终端重新执行三条 `export`。已生成清单时跳过 `subset-prepare`。

```bash
export IMAGENET_ROOT="$HOME/home/datasets/imagenet-1k-subset-60-v1"
export IMAGENET_SPLITS="$HOME/home/tmp/imagenet-1k-subset-36-splits-v1"
export HATTN_IN_OUT="$HOME/home/tmp/hattn-b16-imagenet-subset-36-v1"
bash s-vit/hattention/run_imagenet.sh subset-prepare --per-class 36
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_imagenet.sh smoke
bash s-vit/hattention/run_imagenet.sh status smoke
```

划分全程离线。脚本按类别对现有的 `.JPEG` 文件排序，以固定种子 20261109 分别打乱，取前 36 张能解码的图片。每检查 100 类报告一次进度。某类有效图片不足时会报告类别并停止，保留原图和下载状态，整份清单通过后才会写入目标目录。多余图片留在原处。

每类 30 张用于教师分类头、搜索和蒸馏，共 30,000 张。每类另留 6 张用于内部验证，共 6,000 张。正式训练从中取每类 5 张选择模型，审计覆盖全部 6,000 张，包含选模型用的图片。该结果仅用于内部验证。看到 `smoke_only` 和 `failures {}` 后，可用同一组环境变量执行下文的 `teacher` 等正式阶段。

## 对照实验，冻结同一个 ImageNet-1K 分类头

沿用上方三个环境变量。先检查磁盘余量。两组分别保存搜索与蒸馏的 AdamW 状态、固定结构以及最佳模型，试跑与正式运行也各占一份空间。在同一个输出目录中串行执行。

```bash
df -h "$HOME/home"
export CUDA_VISIBLE_DEVICES=0
RUN=s-vit/hattention/run_imagenet.sh
bash "$RUN" pair smoke
bash "$RUN" pair status smoke
```

两组都出现 `smoke_only` 和 `failures {}` 后运行正式实验。各阶段也可以用 `bash "$RUN" pair all` 连续执行。脚本先执行监督组，再执行特征组。如果某组审计失败，检查失败项并单独执行另一组，例如 `bash "$RUN" feature all`。

```bash
bash "$RUN" teacher
bash "$RUN" status
bash "$RUN" pair search
bash "$RUN" pair status
bash "$RUN" pair distill
bash "$RUN" pair audit
bash "$RUN" pair status
```

- `teacher` 冻结 Google ViT-B/16，提取 CLS 并用标签训练一次共享线性分类头。已有相同配置时复用。两组从相同预训练权重、校准样本、顺序与预算开始，各自搜索结构。分类头从优化器中排除，每轮检查权重不变。无前缀的原始训练入口仍会更新学生分类头。
- `supervised` 采用标签 CE、教师 logits KL、最终 CLS MSE。分类头固定，梯度经分类头传给学生骨干。
- `feature` 的搜索和蒸馏更新只使用教师骨干特征及正则项。冻结教师在同一批图片上额外前向一次，无梯度，无多层特征磁盘缓存。第 4、8、12 个 block 输出按 token 做无仿射 LayerNorm，每层的 CLS 和其余 patch 的 MSE 各占一半。三层损失取均值，再加最终带仿射 LayerNorm 的 CLS MSE。分类头用于校验和评估，标签仍用于训练共享分类头和验证选模。整个实验包含监督环节。
- 两组使用相同的 GeLU 范围惩罚，搜索时另加相同的门控和成本正则项。训练 loss 含义不同，不能直接比较。两组可选出不同结构，比较的是完整流程。
- 共享教师位于 `train/`，两组学生分别位于 `train-supervised/` 与 `train-feature/`。试跑把目录名中的 `train` 换成 `smoke`。使用 `feature` 或 `supervised` 替换 `pair` 可单独运行。MPC 检查也可指定分组，例如 `bash "$RUN" feature block train`，仍须先通过对应的明文审计。
- `pair status` 核对分类头文件哈希、数据划分和训练配置。教师与学生均在同一批 5,000 张内部验证图上比较。两组学生额外比较 6,000 张内部验证图上的 FP32 和输入及权重 Q17 舍入结果。后者包含选模图片。试跑只检查流程，下游迁移效果还需单独测量。

## 磁盘空间受限时使用子集

子集下载按固定版本的上游分片顺序，每类保留最先遇到的 60 张，共 60,000 张。随后按种子 20261109 随机划分为每类 50 张公开训练图和 10 张内部验证图。这是按类别平衡的顺序截取，不是从完整训练集随机抽样。官方验证集和三方预留图片不包含在子集中。每个分片下载后转换并释放，进程中断时重新运行命令。下载前检查磁盘余量低于 15 GiB 时停止，单个分片的下载和并发使用磁盘仍可能降低余量，请监控磁盘。

环境准备参见下文。每个终端执行下列环境变量，子集与原先完整数据集的路径独立。

```bash
export IMAGENET_ROOT="$HOME/home/datasets/imagenet-1k-subset-60-v1"
export IMAGENET_SPLITS="$HOME/home/tmp/imagenet-1k-subset-60-splits-v1"
export HATTN_IN_OUT="$HOME/home/tmp/hattn-b16-imagenet-subset-60-v1"
bash s-vit/hattention/run_imagenet.sh subset-download
bash s-vit/hattention/run_imagenet.sh subset-prepare
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_imagenet.sh smoke
bash s-vit/hattention/run_imagenet.sh status smoke
```

下载需已获 ImageNet 数据集访问权限的 Hugging Face read token。完整训练将使用 50,000 张公开图，模型选择从 10,000 张内部验证图取 5,000 张，最终审计用全部内部验证图。该子集规模较小，效果需要实测。

本实验从 Google ImageNet-21K 的 `ViT-B_16.npz` 开始，使用 ImageNet-1K 公开训练样本拟合 1000 类教师分类头、搜索结构并蒸馏固定学生。学生保留 12 层、每层 12 头、197 个 token 和 768 维隐藏表示。教师和学生均使用 pre-LN 残差。

公开阶段允许反向传播。后续在 CIFAR-10、CIFAR-100 或 SVHN 做零阶迁移时，要为目标任务单独建立分类头、划分数据和测量微调前基线。本流程不读取这三个下游数据集。此前的 [CIFAR-10 蒸馏入口](VIT21K.md) 仍可单独复现。

## 服务器准备

在 [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) 查看条款并按需要申请访问。获批后使用有该数据集读取权限的个人令牌。下载命令优先读取本机 Hugging Face 登录信息或 `HF_TOKEN`，否则在终端隐藏输入。避免将令牌写进命令、日志和 Git。

在 `selma-plus` 环境执行。下载依赖单独放在临时目录，仅下载阶段加入 Python 路径。建议预留约 180 GiB 和至少 130 万个空闲 inode，并核对个人配额。数据、权重和训练产物都在仓库外。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
git pull --ff-only origin main
df -h "$HOME/home"
df -i "$HOME/home"
python -m pip install scipy ml-collections 'pyarrow>=14'
python -m pip install --target "$HOME/home/tmp/imagenet-download-deps" 'huggingface_hub>=0.26,<1'
bash s-vit/hattention/run_imagenet.sh weights
bash s-vit/hattention/run_imagenet.sh download
bash s-vit/hattention/run_imagenet.sh prepare
bash s-vit/hattention/run_imagenet.sh status
```

- `weights` 下载或复用 Google NPZ 并核对 SHA-256。CLIP 的 `ViT-B-16.pt` 与该模型不兼容。
- `download` 将首次查询的仓库版本记入 `download.json`，只取 [train 分片](https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/main/data)。每次把一个 Parquet 分片中的原始图片写入 `train/<WNID>/`，记录完成状态，释放临时分片。中断后重复同一命令，跳过已完成分片。勿同时运行多个下载进程。遇到 401 或 403，请核对账户访问权限和令牌权限。
- 如果另有按 WNID 解压的 ILSVRC2012 训练集，可直接 `export IMAGENET_ROOT=/path/to/imagenet` 并从 `prepare` 开始。路径下应有 `train/n01440764/*.JPEG` 等 1000 个类别目录。此时不需要 Hugging Face 或 PyArrow。
- `prepare` 核对仓库中官方 devkit 的 SHA-256、各类别名称和图片数。按类别独立打乱，以最大余数法分层划分，种子为 20261109。清单记录相对文件名及清单 SHA-256，未逐张计算图片哈希。保持原始图片不变，换数据源后重新划分并另设输出目录。已有划分不会被覆盖。
- `VIT21K_BASE` 默认为 `$HOME/home`。其下的默认位置可分别用 `VIT21K_CHECKPOINT`、`IMAGENET_ROOT`、`IMAGENET_SPLITS`、`HATTN_IN_OUT` 覆盖。

| 位置 | 相对默认目录 |
| --- | --- |
| 预训练权重 | models/ViT-B_16.npz |
| 数据 | datasets/imagenet-1k |
| 数据清单 | tmp/imagenet-1k-splits-v1 |
| 实验输出 | tmp/hattn-b16-imagenet-v1 |

## 数据用途

| 划分 | 张数 | 用途 |
| --- | ---: | --- |
| public | 230,610 | 教师分类头、校准、结构搜索、蒸馏、范围检查 |
| val | 128,117 | 类别轮转抽取 5,000 张选择模型，最终全量审计 |
| party0、party1、party2 | 307,480 × 3 | 可用于将来的 ImageNet-1K 实验，本阶段仅读取文件名生成清单 |
| 官方 validation | 50,000 | 保留作最终独立评估，本流程不下载、不使用 |

前三行来自 1,281,167 张官方训练图。预留三份文件清单不规定下游私有数据的划分方式。内部验证集包含用于选模型的 5,000 张，不能据此报告独立测试准确率。上述隔离仅针对本次数据划分，不保证 Google 预训练数据与 ILSVRC2012 的图片互斥。

## 先试跑，再正式训练

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_imagenet.sh smoke
bash s-vit/hattention/run_imagenet.sh status smoke
```

试跑使用 64 张公开图和 32 张内部验证图，三个训练阶段各 1 轮。它只检查数据读取、权重转换、搜索、保存和审计。1000 类分类头尚未覆盖全体类别，试跑准确率没有评价意义。

通过试跑后，以下单卡命令依次执行 `teacher`、`search`、`distill` 和 `audit`。也可将 `all` 替换为各阶段名依次执行。建议先检查教师分类头验证表现和搜索导出的路径，再投入长时间蒸馏。

```bash
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_imagenet.sh all
# 在另一终端查看
bash s-vit/hattention/run_imagenet.sh status
```

- `teacher` 采用 RGB、短边双线性缩放到 256、中心裁剪 224、归一化到 [-1,1]。固定教师骨干，保存公开样本 CLS 特征，按 512 张一批训练新分类头，AdamW 学习率 0.003，无权重衰减，15 轮，按验证 CE 选头。所有阶段的图像处理保持一致。
- `search` 用 128 张公开图拟合各头的校正参数，按重建误差及分母下限选择每层至多 6 个 RSA 头并固定位置。每层其余头共享一个 LSA/Mixer 门控参数。默认全体公开样本训练 1 轮，联合优化学生权重和门控，损失含蒸馏项、范围惩罚、门控 L1 与超预算惩罚。按预算用动态规划离散化，折叠所选路径的增益和偏置到输出投影，导出 `fixed.pt`。
- `distill` 固定结构，在公开集训练学生 10 轮。默认 batch size 16，基础学习率 2e-5，余弦衰减，目标为标签 CE、温度 2 的 KL 蒸馏、CLS 均方误差和 GeLU 范围惩罚之和。每轮优先选验证时没有范围失败的模型，再比较 Top-1 和 CE。记录 `distill.json` 和 `best.pt`。
- `audit` 重新加载选中的学生，在全部公开图和内部验证图上分别用 FP32 及仅输入和权重舍入 Q17 的明文前向检查。范围失败时写入 `report.json` 并退出。正式通过状态为 `plaintext_checked`，试跑为 `smoke_only`。两者均不代表真实三方推理已通过。
- 试跑保存到 `smoke/`，正式运行保存到 `train/`。搜索和蒸馏按轮保存，可用相同配置重跑命令恢复，未完成的轮次会重新训练。参数可传 `--batch-size 8 --feature-batch 16 --workers 4` 等。除工作进程数和路径等外，各阶段参数要一致。更换超参数、预算或数据清单时使用全新的 `HATTN_IN_OUT`。

## 可选的三方成本预算

默认限制全模型最多 48 个 LSA 头。这个数量预算只用于结构对照，不能解释为 MPC 时间或加速比。若需要实测时间约束，可以先在目标服务器运行以下命令。此阶段不需要 ImageNet 图片。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_imagenet.sh costs
```

它对 Q17、B=1、H=12、N=197、D=64 的三方宽范围注意力测量 91 种 RSA、LSA、Mixer 数量组合。默认热身后测量三次，可在中断后重用已有组合报告。只有正确性检查通过且元数据兼容的完整表可用于搜索。选择与该表匹配的 12 层注意力核心在线总秒数预算，随后在启动相关训练阶段前设置 `HATTN_COST_TABLE="$HOME/home/tmp/hattn-b16-imagenet-v1/costs.json"` 与 `HATTN_BUDGET_SECONDS` 并导出两个变量。该预算不含投影、其他算子及离线阶段，最终须另测端到端耗时。

## 真实三方对照

先用一张公开图比较首层输出，检查绝对和相对误差。试跑模型可执行 `block smoke`。正式学生检查通过后，再用同一张公开图检查 12 层输出与 Top-1。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_imagenet.sh block
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_imagenet.sh mpc
```

在 `block-train/comparison.json` 与 `mpc-train/comparison.json` 查看误差。只有首层时没有 Top-1。一次对照无法证明全量精度或协议安全。已有 CPU 宽范围 RSA 极小分母回归用例在 N=100 上出现过超过 0.10 的最大绝对误差。ImageNet 明文审计将分母下限保持在校准用的 0.002，这是一项筛查，不能保证密文中间值的数值精度。保留原测试阈值，单独复核该误差后再评价 MPC 适用性。

## 首尾两层 G2 等价缩放与审计

对已经完成 `feature audit` 的学生执行下列操作。原报告可以是 `range_failure`。无需重新训练、下载或拟合分类头。只读取原有 `train-feature/best.pt`、`report.json`、图片及清单。转换后的模型和报告写入独立的 `train-feature-g2/`。重复执行会核对来源、权重和分层参数，避免再次缩放同一份权重。

```bash
cd "$HOME/home/selma-plus-code"
conda activate selma-plus
export IMAGENET_ROOT="$HOME/home/datasets/imagenet-1k-subset-60-v1"
export IMAGENET_SPLITS="$HOME/home/tmp/imagenet-1k-subset-36-splits-v1"
export HATTN_IN_OUT="$HOME/home/tmp/hattn-b16-imagenet-subset-36-v1"
CUDA_VISIBLE_DEVICES=0 bash s-vit/hattention/run_imagenet.sh feature-g2 audit
bash s-vit/hattention/run_imagenet.sh feature-g2 status
```

第 1 和第 12 层采用 s=0.75。利用 G2(sx, sμ) = s G2(x, μ)，把 FC1 权重及偏置乘 s、FC2 权重除以 s，保持 FC2 偏置不变。每层 μ 显式写入新版模型并在三方预处理时使用，其他层沿用 μ₀。旧模型继续使用原参数。范围检查仍使用 GeLU 绝对值 12 和 ImageNet 明文 RSA 分母下限 0.002。该恒等式对实数成立，浮点舍入和 Q17 编码会引入差异。

默认对 30,000 张公开训练图及 6,000 张内部验证图各执行 FP32 和输入、权重舍入 Q17 两轮。原模型和新模型对同一批图片做配对比较，合计 144,000 个样本前向。每份结果的 `vs_original` 表示相对相同精度的原模型的变化，包含 Top-1 差值（百分点）、预测类别变化张数及 logits 最大和平均绝对误差。旧模型仅作明文参照。训练图和内部验证图均用于范围检查，验证图含选模图片。若显存不足，可用 `feature-g2 audit --batch-size 8`。试跑使用 `feature-g2 audit smoke` 和 `feature-g2 status smoke`，要求已有对应的 `smoke-feature/report.json`。

确认范围状态为 `plaintext_checked`、失败列表为空且精度差异可接受后，再依次检查一张公开图的首层、完整三方前向。首层比较结果位于 `block-train-feature-g2/comparison.json`，全模型位于 `mpc-train-feature-g2/comparison.json`。每个命令需要三个可用的 CUDA 设备以及全新的对照输出目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_imagenet.sh feature-g2 block
CUDA_VISIBLE_DEVICES=0,1,2 bash s-vit/hattention/run_imagenet.sh feature-g2 mpc
```

若审计返回 `range_failure`，查看状态和报告的 `audit` 字段，暂停三方测试。明文舍入检查没有模拟全部中间定点运算。即使通过，也不能保证新样本均在范围内或协议安全。三方入口只用于公开样本的实验性数值对照。
