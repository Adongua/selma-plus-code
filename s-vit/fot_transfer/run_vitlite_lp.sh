#!/usr/bin/env bash
# Exact Adam on frozen ViTLite CLS features for CIFAR-10 and CIFAR-100.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/s-vit/fot_transfer/vitlite_cifar.sh"
out="${VITLITE_LP_OUT:-$base/tmp/vitlite-cifar-lp-v1}"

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
    both) datasets=(cifar10 cifar100) ;;
    cifar10|cifar100) datasets=("$2") ;;
    *) usage ;;
esac

queue=("${datasets[@]}")
command_for() {
    vitlite_command "$1" vitlite_lp
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
