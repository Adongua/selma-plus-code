#!/usr/bin/env bash
# Tiny-ImageNet BS=4. Never overwrite or repeat a completed job.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${G2_MPC_OUT:-$base/tmp/hattn-b16-g2-mpc-v1}"
archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
    archive="$archive.zip"
fi
splits="${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}"
checkpoint="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

run_method() {
    local method="$1" key="$1"
    if [[ "$method" == fot ]]; then key=full-tiny-imagenet; fi
    if [[ "$method" == public-ttp ]]; then key=full-ttp-tiny-imagenet; fi
    if [[ -e "$out/$key" ]]; then
        python - "$out/$key/report.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file() or json.loads(p.read_text())['status'] != 'completed':
    raise SystemExit(f'Incomplete run in {p.parent}. Inspect before retrying. No overwrite.')
print('Reusing', p)
PY
        return
    fi
    if [[ "$method" == fot ]]; then
        bash "$repo/s-vit/fot_transfer/run_g2_mpc.sh" full tiny-imagenet --batch-size 4 --steps 6 --warmup 1
    elif [[ "$method" == public-ttp ]]; then
        echo 'Public diagnostic: a fourth local process will see all classifier gradients.'
        python -u -m fot_transfer.g2_mpc full --dataset tiny-imagenet --device cuda \
            --batch-size 4 --steps 6 --warmup 1 --public-ttp-gradient --output "$out/$key" \
            --archive "$archive" --splits "$splits" \
            --student "${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
    else
        python -u -m fot_transfer.g2_baselines "$method" --output "$out/$key" \
            --archive "$archive" --splits "$splits" --checkpoint "$checkpoint" \
            --chunk "${G2_ADAM_CHUNK:-2097152}"
    fi
}

case "${1:-status}" in
    status) ;;
    sft|pt|fot|public-ttp) run_method "$1" ;;
    baselines) run_method pt; run_method sft ;;
    *) echo 'usage: bash run_g2_table.sh status|sft|pt|baselines|fot|public-ttp' >&2; exit 2 ;;
esac
python -m fot_transfer.g2_table "$out"
