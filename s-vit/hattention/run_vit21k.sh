#!/usr/bin/env bash
# Own output tree. Reuse the public Google ViT probe, never the private LOZO runs.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${HATTN_B16_OUT:-$base/tmp/hattn-b16-cifar10-v1}"
head="${VIT21K_HEAD:-${VIT21K_OUT:-$base/tmp/vit21k-cifar10-v1}/probe/head.pt}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
data=(--archive "$base/datasets/cifar-10-python.tar.gz"
      --splits "${VIT21K_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}")
case "${1:-}" in
  smoke|train)
    stage=$1
    shift
    if [[ ! -r "$head" ]]; then
        [[ -z "${VIT21K_HEAD:-}" ]] || { echo "Missing VIT21K_HEAD: $head" >&2; exit 1; }
        bash "$repo/s-vit/fot_transfer/run_vit21k.sh" probe
    fi
    extra=()
    if [[ "$stage" == smoke ]]; then
        extra=(--public-samples 320 --val-samples 100 --calibration-samples 128 --epochs 2 --batch-size 8)
    fi
    python -u -m hattention.distill_vit21k "${data[@]}" --head "$head" \
      --checkpoint "${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}" --device "$device" \
      --output "$out/$stage" "${extra[@]}" "$@"
    ;;
  status)
    python - "$out/${2:-train}/report.json" <<'PY'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"No student report yet at {path}")
r = json.loads(path.read_text())
print(r["status"], path)
if "error" in r:
    print(r["error"])
if "teacher" in r:
    print("heads", r["calibration"]["heads"])
    for tag, values in [("teacher", r["teacher"]), ("initial", r["initial"]["validation"])]:
        print(f'{tag} | n={values["samples"]} | Top-1 {values["top1"]:.2%} | CE {values["loss"]:.6f}')
for row in r["epochs"]:
    v = row["validation"]
    print(f'epoch {row["epoch"]} | train CE {row["training"]["ce"]:.6f} | val Top-1 {v["top1"]:.2%} | '
          f'val CE {v["loss"]:.6f} | range failures {row["validation_range_failures"]}')
if "audit" in r:
    print("best epoch", r["selected"]["epoch"], "range failures", r["audit"]["failures"])
    print("Q17 inputs and weights only", r["audit"]["val_q17_inputs_weights"]["metrics"])
PY
    ;;
  block|mpc)
    extra=()
    if [[ "$1" == block ]]; then extra=(--first-block); fi
    python -u -m hattention.check_vit21k "${data[@]}" --student "$out/${2:-train}" \
      --device "$device" --output "$out/$1-${2:-train}" "${extra[@]}"
    ;;
  *) echo "usage: bash run_vit21k.sh smoke|train|status [train|smoke]|block [train|smoke]|mpc" >&2; exit 2 ;;
esac
