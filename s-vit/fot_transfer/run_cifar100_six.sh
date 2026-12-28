#!/usr/bin/env bash
# CIFAR-100 fine labels. Reuse the LP split, never its trained head.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${CIFAR100_SIX_OUT:-$base/tmp/vitb16-cifar100-six-v1}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

mode=${1:-status}
queue=(zo-sft zo-pt zo-lora sft pt lora-adamw)
case "$mode" in
    pilot|run) suffix="" ;;
    zo-full) suffix=""; queue=(zo-sft zo-pt zo-lora) ;;
    smoke) suffix="-smoke" ;;
    status) suffix="-status" ;;
    *) echo "Usage: bash $0 [pilot|zo-full|run|smoke|status]" >&2; exit 2 ;;
esac

command_for() {
    case "$1" in
        zo-sft)
            cmd=(python -u -m fot_transfer.g2_mezo "mezo$suffix" --student "$src/train-feature"
                 --lr 1e-5 --sigma 1e-4) ;;
        zo-pt|zo-lora)
            cmd=(python -u -m fot_transfer.g2_lora "mezo-${1#zo-}$suffix" --student "$src/train-feature"
                 --lr 1e-4 --head-lr 1e-4 --sigma 1e-3) ;;
        sft|pt|lora-adamw)
            cmd=(python -u -m fot_transfer.g2_lora "$1$suffix" --original-checkpoint "$weights") ;;
        *) echo "Unknown method $1" >&2; exit 2 ;;
    esac
    if [[ $mode == pilot && $1 == zo-* ]]; then cmd+=(--pilot); fi
    cmd+=(--dataset cifar100 --archive "$archive" --splits "$splits" --output "$out" --device "$device")
}

check_inputs() {
    local files=("$archive" "$src/train-feature/best.pt" "$src/train-feature/distill.json")
    if [[ $mode != zo-full ]]; then files+=("$weights"); fi
    for file in "${files[@]}"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
    # Validate or create the shared split once before starting concurrent jobs.
    python -u -m fot_transfer.cifar100 --archive "$archive" --splits "$splits"
    if [[ $mode == pilot ]]; then
        echo "原始基线 3 种子 × 5 轮，G2 零阶 1 种子 × 1 轮。检查结果后用 zo-full 续跑。"
    fi
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
