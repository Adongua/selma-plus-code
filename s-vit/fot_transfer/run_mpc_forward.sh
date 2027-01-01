#!/usr/bin/env bash
# Public Tiny-ImageNet BS=4. No training, no feature cache, no external dealer.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
    archive="$archive.zip"
fi
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec python -u -m fot_transfer.mpc_forward "$@" \
    --output "${MPC_FORWARD_OUT:-$base/tmp/mpc-forward-tiny-v1}" \
    --archive "$archive" --splits "${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}" \
    --checkpoint "${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}" \
    --student "${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature" \
    --mpcvit-root "$repo/mpcvit" \
    --lite-checkpoint "${VITLITE_CHECKPOINT:-$repo/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar}" \
    --fixed-student "${VITLITE_STUDENT:-$base/tmp/hattention-distill-0.5-resume200-v1/epoch-0189.pt}"
