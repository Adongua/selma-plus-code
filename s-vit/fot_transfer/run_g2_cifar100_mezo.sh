#!/usr/bin/env bash
# Large-batch G2 MeZO, independent of the original ViT and BS=4 studies.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${G2_CIFAR100_MEZO_OUT:-$base/tmp/g2-vitb16-cifar100-mezo-v1}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [A B C D]  or  bash $0 confirm <arms...>" >&2
    exit 2
}
mode=${1:-status}
case "$mode" in
    smoke|pilot|run|status) ;;
    confirm) (( $# > 1 )) || usage ;;
    *) usage ;;
esac
queue=(A B C D)
if (( $# > 1 )); then
    shift
    queue=()
    seen=" "
    for arm in "$@"; do
        case "$arm" in
            A|B|C|D) ;;
            *) usage ;;
        esac
        [[ $seen != *" $arm "* ]] || usage
        seen+="$arm "
        queue+=("$arm")
    done
fi

command_for() {
    cmd=(python -u -m fot_transfer.g2_cifar100_mezo "$mode" "$1" --archive "$archive"
         --splits "$splits" --student "$src" --output "$out" --device "$device")
}

check_inputs() {
    for file in "$archive" "$src/best.pt" "$src/distill.json"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
    python -u -m fot_transfer.cifar100 --archive "$archive" --splits "$splits"
    echo "G2 ViT-B/16 | CIFAR-100 | $mode | ${queue[*]} | $out"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
