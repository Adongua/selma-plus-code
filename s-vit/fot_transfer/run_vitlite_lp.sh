#!/usr/bin/env bash
# Exact Adam on frozen ViTLite CLS features for CIFAR-10 and CIFAR-100.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${VITLITE_LP_OUT:-$base/tmp/vitlite-cifar-lp-v1}"
checkpoint="${VITLITE_CHECKPOINT:-$repo/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar}"
student="${VITLITE_STUDENT:-$base/tmp/hattention-distill-0.5-resume200-v1/epoch-0189.pt}"
device="${VITLITE_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

usage() {
    echo "Usage: bash $0 [smoke|run|status] [cifar10|cifar100|both]" >&2
    exit 2
}
(( $# <= 2 )) || usage
mode=${1:-status}
case "$mode" in
    smoke|run|status) ;;
    *) usage ;;
esac
case "${2:-both}" in
    both) queue=(cifar10 cifar100) ;;
    cifar10|cifar100) queue=("$2") ;;
    *) usage ;;
esac

dataset_paths() {
    case "$1" in
        cifar10)
            archive="${CIFAR10_ARCHIVE:-$base/datasets/cifar-10-python.tar.gz}"
            splits="${CIFAR10_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}" ;;
        cifar100)
            archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
            splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}" ;;
    esac
}
command_for() {
    dataset_paths "$1"
    cmd=(python -u -m fot_transfer.vitlite_lp "$mode" "$1" --output "$out" --device "$device"
         --archive "$archive" --splits "$splits" --mpcvit-root "$repo/mpcvit"
         --checkpoint "$checkpoint" --fixed-student "$student" --eval-batch "${VITLITE_EVAL_BATCH:-16}")
}
check_inputs() {
    local dataset file
    for file in "$checkpoint" "$student"; do
        [[ -r $file ]] || { echo "缺少权重 $file" >&2; exit 1; }
    done
    for dataset in "${queue[@]}"; do
        dataset_paths "$dataset"
        [[ -r $archive ]] || { echo "缺少归档 $archive" >&2; exit 1; }
        if [[ $dataset == cifar10 && ! -e $splits ]]; then
            python -m fot_transfer.prepare --archive "$archive" --output "$splits"
        fi
    done
    echo "ViTLite LP | $mode | ${queue[*]} | $out"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
