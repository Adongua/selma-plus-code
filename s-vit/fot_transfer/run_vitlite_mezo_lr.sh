#!/usr/bin/env bash
# Two-epoch CIFAR-10 sweep and five-epoch confirmation of B, D and F.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/s-vit/fot_transfer/vitlite_cifar.sh"
datasets=(cifar10)
out="${VITLITE_MEZO_LR_OUT:-$base/tmp/vitlite-cifar10-mezo-lr-v1}"
reference="${VITLITE_MEZO_OUT:-$base/tmp/vitlite-cifar-mezo-v1}/cifar10/train"

usage() {
    echo "Usage: bash $0 [smoke|run|status] [A B C D E F]" >&2
    echo "       bash $0 [confirm|confirm-status] [B D F]" >&2
    exit 2
}
mode=${1:-status}
case "$mode" in
    smoke|run|status) queue=(A B C D E F) ;;
    confirm|confirm-status) queue=(B D F) ;;
    *) usage ;;
esac
if (( $# > 1 )); then
    shift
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
    vitlite_command cifar10 vitlite_mezo --arm "$1" --reference "$reference"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
