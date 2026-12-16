#!/usr/bin/env bash
# Run from a selma-plus environment. All data paths can also be supplied locally.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
work="$HOME/home/tmp"
root="${FULL_ZO_OUT:-$work/full-zo-cifar10-v1}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

stage="${1:-screen}"
module=fot_transfer.full_zo_study
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
  smoke)
    config=(--steps 4 --step-interval 3 --train-eval-samples 16 --val-samples 100
            --eval-every-steps 4 --log-every 1 --lrs 1e-6) ;;
  screen)
    config=(--steps 1200 --eval-every-steps 600 --seeds 20261107) ;;
  confirm)
    config=(--steps 4800 --eval-every-steps 1200 --seeds 20261108 20261109 20261110
            --select-from "$root/screen") ;;
  lozo-lr)
    config=(--methods lozo --seeds 20261108 20261109 20261110
            --steps 10002 --eval-every-steps 1200 --log-every 100
            --batch-size 4 --sigma 0.001 --lozo-rank 4 --step-interval 100
            --lozo-baseline "${LOZO_BASELINE:-$work/lozo-epoch1-v1/screen}"
            --decay-after 4800) ;;
  lozo-sweep|lozo-sigma-batch)
    config=(--methods lozo --seeds 20261108 20261109 20261110
            --steps 4800 --cosine-steps 10002 --eval-every-steps 1200 --log-every 100
            --batch-size 4 --sigma 0.001 --lozo-rank 4 --step-interval 100
            "--${stage}-from" "${LOZO_LR_DIR:-$work/lozo-lr-v1/lozo-lr}") ;;
  lozo-probe)
    module=fot_transfer.lozo_scope_probe
    config=(--device cuda) ;;
  lozo-signal)
    module=fot_transfer.lozo_signal
    config=(--source "${LOZO_SIGMA_BATCH_DIR:-$work/lozo-sigma-batch-v1/lozo-sigma-batch}") ;;
  lozo-guidance)
    module=fot_transfer.lozo_guidance
    config=(--source "${LOZO_MOMENTUM_DIR:-$work/lozo-momentum-v1/lozo-momentum}") ;;
  lozo-sigma-wide|lozo-scope|lozo-momentum|lozo-guided)
    config=(--methods lozo --seeds 20261108 20261109 20261110
            --steps 4800 --cosine-steps 10002 --eval-every-steps 1200 --log-every 100
            --batch-size 4 --sigma 0.002 --lozo-rank 4 --step-interval 100
            "--${stage}-from" "${LOZO_SIGMA_BATCH_DIR:-$work/lozo-sigma-batch-v1/lozo-sigma-batch}") ;;
  lozo-length)
    config=(--methods lozo --seeds 20261108 20261109 20261110
            --steps 30006 --eval-every-steps 1200 --log-every 100
            --batch-size 4 --lozo-rank 4 --step-interval 100
            --lozo-length-from "${LOZO_WIDE_DIR:-$root/lozo-sigma-wide}") ;;
  status)
    exec python -m fot_transfer.full_zo_report "$root/${1:-screen}" ;;
  *)
    echo "usage: bash run_full_zo.sh {smoke|screen|confirm|lozo-lr|lozo-sweep|lozo-sigma-batch|lozo-sigma-wide|lozo-length|lozo-probe|lozo-scope|lozo-signal|lozo-momentum|lozo-guidance|lozo-guided|status [stage]} [flags]" >&2
    exit 2 ;;
esac
exec python -u -m "$module" \
  --archive "$HOME/home/datasets/cifar-10-python.tar.gz" \
  --splits "$work/cifar10-transfer-splits-v1.json" \
  --checkpoint "$repo/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar" \
  --fixed-student "$work/hattention-distill-0.5-resume200-v1/epoch-0189.pt" \
  --mpcvit-root "$repo/mpcvit" --head "$work/cifar10-transfer-head-v1/head.pt" \
  --output "$root/$stage" "${config[@]}" "$@"
