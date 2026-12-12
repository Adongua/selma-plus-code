#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
source_panel="${GRID_OUT:-$HOME/home/tmp/fot-grid-paired-v1}"
output="${FOLLOWUP_OUT:-${source_panel}-followup}"
stage="${1:-scale}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
  scale|lr|directions|blocks|decay) ;;
  *) echo "Usage: bash $0 {scale|lr|directions|blocks|decay} [--resume | --status]"; exit 2 ;;
esac
exec python -u -m fot_transfer.grid_followup "$stage" --panel "$source_panel" --output "$output/$stage" "$@"
