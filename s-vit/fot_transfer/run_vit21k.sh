#!/usr/bin/env bash
# Server defaults follow run_full_zo.sh. Never write weights or outputs into Git.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${VIT21K_OUT:-$base/tmp/vit21k-cifar10-v1}"
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
splits="${VIT21K_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}"
archive="$base/datasets/cifar-10-python.tar.gz"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
stage="${1:-all}"
case "$stage" in
    weights|probe|lozo|all) ;;
    *) echo "usage: bash run_vit21k.sh [weights|probe|lozo|all]" >&2; exit 2 ;;
esac
if [[ "$stage" != lozo ]]; then
    if [[ "$stage" != weights ]]; then
        [[ -r "$archive" && -r "$splits" ]] || { echo "Expected $archive and $splits" >&2; exit 1; }
        [[ ! -e "$out/probe" ]] || { echo "Probe exists. Use lozo or a new VIT21K_OUT." >&2; exit 1; }
    fi
    python -c 'import torch, scipy, ml_collections, PIL, numpy'
    if [[ ! -e "$weights" ]]; then
        mkdir -p "$(dirname "$weights")"
        tmp=$(mktemp "$weights.XXXXXXXX")
        trap 'rm -f "$tmp"' EXIT
        url=$(python -c 'from fot_transfer.vit21k_probe import CHECKPOINT_URL; print(CHECKPOINT_URL)')
        curl -fSL --retry 3 --connect-timeout 20 --output "$tmp" "$url"
        python - "$tmp" <<'PY'
import sys
from fot_transfer.vit21k_probe import CHECKPOINT_SHA256, digest
if digest(sys.argv[1]) != CHECKPOINT_SHA256:
    raise SystemExit("ImageNet-21K checkpoint checksum mismatch")
PY
        ln "$tmp" "$weights"
    fi
    if [[ "$stage" == weights ]]; then
        python - "$weights" <<'PY'
import sys
from fot_transfer.vit21k_probe import CHECKPOINT_SHA256, digest
if digest(sys.argv[1]) != CHECKPOINT_SHA256:
    raise SystemExit("ImageNet-21K checkpoint checksum mismatch")
print("Verified ViT-B/16", sys.argv[1])
PY
        exit 0
    fi
    python -u -m fot_transfer.vit21k_probe --checkpoint "$weights" --splits "$splits" \
        --archive "$archive" --device "${VIT21K_DEVICE:-cuda}" \
        --feature-batch-size "${VIT21K_BATCH:-64}" --output "$out/probe"
fi
if [[ "$stage" != probe ]]; then
    python -u -m fot_transfer.vit21k_head_zo --probe "$out/probe" --output "$out/lozo"
fi
