#!/usr/bin/env bash
# Joint MeZO from the same ViTLite and random head as the CIFAR linear probes.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/s-vit/fot_transfer/vitlite_cifar.sh"
out="${VITLITE_MEZO_OUT:-$base/tmp/vitlite-cifar-mezo-v1}"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [cifar10|cifar100|both] [zo-sft|zo-pt|zo-lora|all]" >&2
    exit 2
}
(( $# <= 3 )) || usage
mode=${1:-status}
case "$mode" in
    smoke|pilot|run) default_dataset=cifar10 ;;
    status) default_dataset=both ;;
    *) usage ;;
esac
case "${2:-$default_dataset}" in
    both) datasets=(cifar10 cifar100) ;;
    cifar10|cifar100) datasets=("${2:-$default_dataset}") ;;
    *) usage ;;
esac
case "${3:-all}" in
    all) methods=(zo-sft zo-pt zo-lora) ;;
    zo-sft|zo-pt|zo-lora) methods=("$3") ;;
    *) usage ;;
esac

queue=()
for dataset in "${datasets[@]}"; do
    for method in "${methods[@]}"; do
        queue+=("$dataset-$method")
    done
done
command_for() {
    vitlite_command "${1%%-*}" vitlite_mezo "${1#*-}"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
