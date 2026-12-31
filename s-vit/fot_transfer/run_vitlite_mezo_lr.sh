#!/usr/bin/env bash
# Two-epoch CIFAR pilots and five-epoch confirmation of the selected rates.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/s-vit/fot_transfer/vitlite_cifar.sh"
usage() {
    echo "Usage: bash $0 [smoke|run|status] [cifar10] [A B C D E F]" >&2
    echo "       bash $0 [smoke|run|status] cifar100 [B D F]" >&2
    echo "       bash $0 [confirm|confirm-status] [cifar10|cifar100] [B D F]" >&2
    exit 2
}
mode=${1:-status}
if (( $# )); then shift; fi
dataset=cifar10
case "${1:-}" in
    cifar10|cifar100) dataset=$1; shift ;;
esac
datasets=("$dataset")
if [[ $dataset == cifar100 ]]; then
    out="${VITLITE_CIFAR100_MEZO_LR_OUT:-$base/tmp/vitlite-cifar100-mezo-lr-v1}"
    queue=(B D F)
else
    out="${VITLITE_MEZO_LR_OUT:-$base/tmp/vitlite-cifar10-mezo-lr-v1}"
    queue=(A B C D E F)
fi
case "$mode" in
    smoke|run|status) ;;
    confirm|confirm-status) queue=(B D F) ;;
    *) usage ;;
esac
if (( $# )); then
    allowed=" ${queue[*]} "
    queue=()
    seen=" "
    for arm in "$@"; do
        [[ $arm == [ABCDEF] && $allowed == *" $arm "* && $seen != *" $arm "* ]] || usage
        seen+="$arm "
        queue+=("$arm")
    done
fi

command_for() {
    vitlite_command "$dataset" vitlite_mezo --arm "$1"
    local reference="${VITLITE_MEZO_OUT:-$base/tmp/vitlite-cifar-mezo-v1}/$dataset/train"
    if [[ $dataset == cifar10 || -d $reference ]]; then
        cmd+=(--reference "$reference")
    fi
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
