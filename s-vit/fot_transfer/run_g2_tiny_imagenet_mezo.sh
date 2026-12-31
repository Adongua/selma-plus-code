#!/usr/bin/env bash
# Large-batch G2 MeZO on Tiny-ImageNet-200. B is an optional second SFT learning rate.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
dataset=tiny-imagenet
out="${G2_TINY_MEZO_OUT:-$base/tmp/g2-vitb16-tiny-imagenet-mezo-v1}"
archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
    archive="$archive.zip"
fi
splits="${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}"
queue=(A C D)
source "$repo/s-vit/fot_transfer/g2_mezo_queue.sh"
