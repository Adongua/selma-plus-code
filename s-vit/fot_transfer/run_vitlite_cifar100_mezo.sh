#!/usr/bin/env bash
# Fixed BS=256. Separate from ViTLite's BS=4 sweep and ViT-B/16 runs.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/s-vit/fot_transfer/vitlite_cifar.sh"
export PYTHONSAFEPATH=1
datasets=(cifar100)
out="${VITLITE_CIFAR100_BATCH_OUT:-$base/tmp/vitlite-cifar100-mezo-bs256-v1}"
reference="${VITLITE_CIFAR100_MEZO_LR_OUT:-$base/tmp/vitlite-cifar100-mezo-lr-v1}/cifar100/train"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [A B C D] or bash $0 confirm <arms...>" >&2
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
        [[ $arm == [ABCD] && $seen != *" $arm "* ]] || usage
        seen+="$arm "
        queue+=("$arm")
    done
fi

command_for() {
    vitlite_command cifar100 vitlite_mezo_batch "$1" --reference "$reference"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
