#!/usr/bin/env bash
# Each visible GPU runs at most one of the four experiments at a time.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${CIFAR10_FOUR_OUT:-$base/tmp/vitb16-cifar10-four-v1}"
zo="${CIFAR10_ZO_OUT:-$base/tmp/g2-mezo-cifar10-lr1e-5-v1}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mode=${1:-status}
case "$mode" in
    run) suffix="" ;;
    smoke) suffix="-smoke" ;;
    status) suffix="-status" ;;
    *) echo "Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 bash $0 [run|smoke|status]" >&2; exit 2 ;;
esac
device="${VIT21K_DEVICE:-cuda}"
archive="$base/datasets/cifar-10-python.tar.gz"
splits="${VIT21K_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}"
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
# Start the double-forward job early when fewer than four GPUs are available.
queue=(zo-sft sft pt lora-adamw)
command_for() {
    if [[ $1 == zo-sft ]]; then
        cmd=(python -u -m fot_transfer.g2_mezo "mezo$suffix" --student "$src/train-feature"
             --output "$zo" --lr 1e-5 --sigma 1e-4)
    else
        cmd=(python -u -m fot_transfer.g2_lora "$1$suffix" --output "$out"
             --original-checkpoint "$weights")
    fi
    cmd+=(--archive "$archive" --splits "$splits" --device "$device")
}
if [[ $mode == status ]]; then
    for method in "${queue[@]}"; do
        echo "========== $method =========="
        command_for "$method"
        "${cmd[@]}"
    done
    exit 0
fi

devices=${CUDA_VISIBLE_DEVICES-0}
if [[ ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Set CUDA_VISIBLE_DEVICES to a comma-separated list of GPU indices." >&2
    exit 2
fi
IFS=, read -ra gpus <<< "$devices"
if [[ $device == cuda ]]; then
    CUDA_VISIBLE_DEVICES="$devices" python -c 'import sys, torch, scipy, ml_collections
if torch.cuda.device_count() != int(sys.argv[1]):
    sys.exit("Check CUDA_VISIBLE_DEVICES (missing or duplicate GPU)")' "${#gpus[@]}"
fi
if [[ $mode == run ]]; then
    for file in "$weights" "$archive" "$splits" \
                "$src/train-feature/best.pt" "$src/train-feature/distill.json"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
fi
mkdir -p "$out/logs"
pids=()
jobs=()
failed=0
stop_jobs() {
    for pid in "${pids[@]}"; do
        if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    wait || true
    exit 130
}
trap stop_jobs INT TERM HUP
next=0
active=0
while (( next < ${#queue[@]} || active > 0 )); do
    for i in "${!gpus[@]}"; do
        pid=${pids[$i]:-}
        if [[ -n $pid ]]; then
            if kill -0 "$pid" 2>/dev/null; then continue; fi
            if wait "$pid"; then
                echo "完成 ${jobs[$i]}"
            else
                echo "失败 ${jobs[$i]}，请检查 $out/logs/${jobs[$i]}-$mode.log" >&2
                failed=1
            fi
            active=$((active-1))
            pids[$i]=''
        fi
        if (( next >= ${#queue[@]} )); then continue; fi
        method=${queue[$next]}
        command_for "$method"
        log="$out/logs/$method-$mode.log"
        CUDA_VISIBLE_DEVICES="${gpus[$i]}" "${cmd[@]}" >>"$log" 2>&1 &
        pids[$i]=$!
        jobs[$i]=$method
        echo "启动 $method | $device 槽位 ${gpus[$i]} | PID $! | $log"
        active=$((active+1))
        next=$((next+1))
    done
    if (( active )); then sleep 2; fi
done
exit "$failed"
