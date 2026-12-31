# Shared dispatch for the large-batch G2 MeZO studies.
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
device="${VIT21K_DEVICE:-cuda}"
# Avoid shadowing the standard library's select when launched from fot_transfer/.
export PYTHONSAFEPATH=1
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

usage() {
    echo "Usage: bash $0 [smoke|pilot|run|status] [A B C D]  or  bash $0 confirm <arms...>" >&2
    exit 2
}
mode=${1:-status}
case "$mode" in
    smoke|pilot|run|status) ;;
    confirm) (( $# > 1 )) || usage ;;
    *) usage ;;
esac
if (( $# > 1 )); then
    shift
    queue=()
    seen=" "
    for arm in "$@"; do
        case "$arm" in
            A|B|C|D) ;;
            *) usage ;;
        esac
        [[ $seen != *" $arm "* ]] || usage
        seen+="$arm "
        queue+=("$arm")
    done
fi

command_for() {
    cmd=(python -u -m fot_transfer.g2_cifar100_mezo "$mode" "$1" --dataset "$dataset" --archive "$archive"
         --splits "$splits" --student "$src" --output "$out" --device "$device")
}

check_inputs() {
    for file in "$archive" "$src/best.pt" "$src/distill.json"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
    if [[ $dataset == cifar100 ]]; then
        python -u -m fot_transfer.cifar100 --archive "$archive" --splits "$splits"
    elif [[ ! -f $splits ]]; then
        # Create once before dispatch. Each worker verifies the data and manifest.
        python -u -m fot_transfer.tiny_imagenet --archive "$archive" --splits "$splits"
    fi
    echo "G2 ViT-B/16 | $dataset | $mode | ${queue[*]} | $out"
}
source "$repo/s-vit/fot_transfer/cifar_queue.sh"
