# Sourced by the CIFAR launchers. command_for fills cmd for a single method.
if [[ $mode == status || $mode == confirm-status ]]; then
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
check_inputs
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
next_log=$((SECONDS+60))
while (( next < ${#queue[@]} || active > 0 )); do
    for i in "${!gpus[@]}"; do
        pid=${pids[$i]:-}
        if [[ -n $pid ]]; then
            if kill -0 "$pid" 2>/dev/null; then
                if (( SECONDS >= next_log )); then
                    echo "[${jobs[$i]}] $(tail -n 1 "$out/logs/${jobs[$i]}-$mode.log")"
                fi
                continue
            fi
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
    if (( SECONDS >= next_log )); then next_log=$((SECONDS+60)); fi
    if (( active )); then sleep 2; fi
done
exit "$failed"
