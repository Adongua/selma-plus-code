#!/usr/bin/env bash
# Single-seed original ViT-B/16 batch-size diagnostic, independent of the G2 runs.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${CIFAR100_MEZO_OUT:-$base/tmp/vitb16-cifar100-mezo-v1}"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [A B C D ref4]" >&2
    exit 2
}
mode=${1:-status}
case "$mode" in
    smoke|pilot|run|status) ;;
    *) usage ;;
esac
queue=(A B C D)
if (( $# > 1 )); then
    shift
    queue=()
    seen=" "
    for arm in "$@"; do
        case "$arm" in
            A|B|C|D|ref4) ;;
            *) usage ;;
        esac
        [[ $seen != *" $arm "* ]] || usage
        seen+="$arm "
        queue+=("$arm")
    done
fi

command_for() {
    cmd=(python -u -m fot_transfer.cifar100_mezo "$mode" "$1" --archive "$archive"
         --splits "$splits" --checkpoint "$weights" --output "$out" --device "$device")
}

check_inputs() {
    for file in "$archive" "$weights"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
    python -u -m fot_transfer.cifar100 --archive "$archive" --splits "$splits"
    echo "原始 ViT-B/16 | CIFAR-100 | $mode | ${queue[*]} | $out"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
