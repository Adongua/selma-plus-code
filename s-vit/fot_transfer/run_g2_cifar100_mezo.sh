#!/usr/bin/env bash
# Large-batch G2 MeZO, independent of the original ViT and BS=4 studies.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
dataset=cifar100
out="${G2_CIFAR100_MEZO_OUT:-$base/tmp/g2-vitb16-cifar100-mezo-v1}"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
queue=(A B C D)
source "$repo/s-vit/fot_transfer/g2_mezo_queue.sh"
