#!/usr/bin/env bash
# One visible GPU per worker. The continuation can split its two q values across two cards.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${G2_CIFAR100_MUON_OUT:-$base/tmp/g2-vitb16-cifar100-zo-muon-v1}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
export PYTHONSAFEPATH=1
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if (( $# == 0 )); then set -- status; fi
if [[ $1 == smoke || $1 == pilot || $1 == run || $1 == extend ]]; then
    for file in "$archive" "$src/best.pt" "$src/distill.json"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
fi
device="${VIT21K_DEVICE:-cuda}"
cmd=(python -u -m fot_transfer.g2_cifar100_muon)
inputs=(--archive "$archive" --splits "$splits" --student "$src" --output "$out" --device "$device")
if [[ $1 == extend && $# == 1 && $device == cuda && ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+),([0-9]+)$ ]]; then
    first=${BASH_REMATCH[1]}
    second=${BASH_REMATCH[2]}
    [[ $first != "$second" ]] || { echo "请指定两张不同的显卡" >&2; exit 2; }
    echo "ZO-Muon q=8 使用 GPU ${first}，q=16 使用 GPU ${second}"
    CUDA_VISIBLE_DEVICES="$first" "${cmd[@]}" extend 8 "${inputs[@]}" &
    pid8=$!
    CUDA_VISIBLE_DEVICES="$second" "${cmd[@]}" extend 16 "${inputs[@]}" &
    pid16=$!
    stop_muon_workers() {
        trap - INT TERM
        for pid in $(jobs -pr); do
            kill -TERM "$pid" 2>/dev/null || true
        done
        wait
        exit 130
    }
    trap stop_muon_workers INT TERM
    rc=0
    wait "$pid8" || rc=$?
    wait "$pid16" || rc=$?
    trap - INT TERM
    "${cmd[@]}" extend-status "${inputs[@]}"
    exit "$rc"
fi
exec "${cmd[@]}" "$@" "${inputs[@]}"
