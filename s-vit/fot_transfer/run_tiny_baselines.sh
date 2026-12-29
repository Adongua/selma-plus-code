#!/usr/bin/env bash
# Tiny-ImageNet-200 on the original Google ViT-B/16. Independent of G2 and CIFAR runs.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${TINY_BASELINES_OUT:-$base/tmp/vitb16-tiny-imagenet-baselines-v1}"
splits="${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}"
archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
    archive="$archive.zip"
fi
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [pt lora sft]" >&2
    exit 2
}
mode=${1:-status}
case "$mode" in
    smoke|status) suffix="-$mode" ;;
    run|pilot) suffix="" ;;
    *) usage ;;
esac

queue=(pt lora sft)
if (( $# > 1 )); then
    shift
    queue=()
    seen=" "
    for method in "$@"; do
        case "$method" in
            pt|lora|sft) ;;
            *) usage ;;
        esac
        [[ $seen != *" $method "* ]] || usage
        seen+="$method "
        queue+=("$method")
    done
fi

command_for() {
    local stage=$1
    if [[ $stage == lora ]]; then stage=lora-adamw; fi
    cmd=(python -u -m fot_transfer.g2_lora "$stage$suffix" --dataset tiny-imagenet
         --original-checkpoint "$weights" --output "$out" --archive "$archive"
         --splits "$splits" --device "$device" --eval-batch "${TINY_EVAL_BATCH:-16}")
    if [[ $mode == pilot ]]; then cmd+=(--pilot); fi
}

check_inputs() {
    for file in "$archive" "$weights"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
    # Create the manifest once before dispatch. Each worker verifies its own input.
    if [[ ! -f $splits ]]; then
        python -u -m fot_transfer.tiny_imagenet --archive "$archive" --splits "$splits"
    fi
    echo "原始 ViT-B/16 | Tiny-ImageNet | $mode | ${queue[*]} | $out"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
