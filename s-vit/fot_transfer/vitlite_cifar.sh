# Shared by the ViTLite LP and MeZO launchers. Prepare each split before dispatch.
base="${VIT21K_BASE:-$HOME/home}"
checkpoint="${VITLITE_CHECKPOINT:-$repo/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar}"
student="${VITLITE_STUDENT:-$base/tmp/hattention-distill-0.5-resume200-v1/epoch-0189.pt}"
device="${VITLITE_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

dataset_paths() {
    case "$1" in
        cifar10)
            archive="${CIFAR10_ARCHIVE:-$base/datasets/cifar-10-python.tar.gz}"
            splits="${CIFAR10_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}" ;;
        cifar100)
            archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
            splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}" ;;
    esac
}
vitlite_command() {
    local dataset=$1 module=$2
    shift 2
    dataset_paths "$dataset"
    cmd=(python -u -m "fot_transfer.$module" "$mode" "$dataset" "$@" --output "$out" --device "$device"
         --archive "$archive" --splits "$splits" --mpcvit-root "$repo/mpcvit"
         --checkpoint "$checkpoint" --fixed-student "$student" --eval-batch "${VITLITE_EVAL_BATCH:-16}")
}
check_inputs() {
    local dataset file
    for file in "$checkpoint" "$student"; do
        [[ -r $file ]] || { echo "缺少权重 $file" >&2; exit 1; }
    done
    for dataset in "${datasets[@]}"; do
        dataset_paths "$dataset"
        [[ -r $archive ]] || { echo "缺少归档 $archive" >&2; exit 1; }
        if [[ -e $splits ]]; then continue; fi
        if [[ $dataset == cifar10 ]]; then
            python -m fot_transfer.prepare --archive "$archive" --output "$splits"
        else
            python -m fot_transfer.cifar100 --archive "$archive" --splits "$splits"
        fi
    done
    echo "ViTLite | $mode | ${queue[*]} | $out"
}
