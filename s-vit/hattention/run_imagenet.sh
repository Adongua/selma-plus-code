#!/usr/bin/env bash
# Separate from run_vit21k.sh (CIFAR-10). Never bootstrap an ImageNet run from a CIFAR head.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
data="${IMAGENET_ROOT:-$base/datasets/imagenet-1k}"
splits="${IMAGENET_SPLITS:-$base/tmp/imagenet-1k-splits-v1}"
out="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-v1}"
weights="${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}"
device="${VIT21K_DEVICE:-cuda}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
stage="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
mode=original
suffix=""
case "$stage" in
  feature-g2)
    suffix="-feature-g2"
    stage="${1:-help}"
    case "$stage" in
      audit)
        shift
        branch=train
        extra=()
        if [[ "${1:-}" == smoke ]]; then
          branch=smoke
          shift
          extra+=(--smoke --batch-size 4)
        fi
        python -u -m hattention.rescale_imagenet --student "$out/$branch-feature" \
          --root "$data" --manifest "$splits" --device "$device" "${extra[@]}" "$@"
        exit 0
        ;;
      status|block|mpc) shift ;;
      *) echo "usage: bash run_imagenet.sh feature-g2 audit|status|block|mpc [smoke]" >&2; exit 2 ;;
    esac
    ;;
  pair)
    case "${1:-}" in
      status) exec python "$repo/s-vit/hattention/imagenet_comparison.py" "$out/${2:-train}" ;;
      smoke|search|distill|audit|all) ;;
      *) echo "usage: bash run_imagenet.sh pair smoke|search|distill|audit|all|status" >&2; exit 2 ;;
    esac
    bash "$0" supervised "$@"
    bash "$0" feature "$@"
    exit 0
    ;;
  supervised|feature)
    mode="$stage"
    suffix="-$mode"
    stage="${1:-help}"
    case "$stage" in
      smoke|search|distill|audit|all|status|mpc|block) shift ;;
      *) echo "expected a student stage after $mode" >&2; exit 2 ;;
    esac
    ;;
esac
case "$stage" in
  weights)
    bash "$repo/s-vit/fot_transfer/run_vit21k.sh" weights
    ;;
  download|prepare|subset-download|subset-prepare)
    if [[ "$stage" == *download && -d "$base/tmp/imagenet-download-deps" ]]; then
      export PYTHONPATH="$base/tmp/imagenet-download-deps:$PYTHONPATH"
    fi
    python -u -m hattention.imagenet_data "$stage" --root "$data" --manifest "$splits" "$@"
    ;;
  costs)
    python -u -m hattention.calibrate_group_costs --wide-hybrid --shape 1x12x197x64 \
      --all-counts --resume --output-root "$out/costs" --table-output "$out/costs.json" "$@"
    ;;
  teacher|search|distill|audit|all|smoke)
    extra=()
    branch=train
    if [[ "$stage" == smoke ]]; then
      branch=smoke
      stage=all
      extra+=(--smoke --batch-size 4 --feature-batch 8)
    fi
    [[ -r "$splits/manifest.json" ]] || { echo "Missing $splits/manifest.json. Run prepare first." >&2; exit 1; }
    if [[ ! -r "$weights" ]]; then bash "$repo/s-vit/fot_transfer/run_vit21k.sh" weights; fi
    if [[ -n "${HATTN_COST_TABLE:-}" ]]; then
        extra+=(--cost-table "$HATTN_COST_TABLE" --budget-seconds "${HATTN_BUDGET_SECONDS:?set an attention budget in seconds}")
    fi
    python -u -m hattention.distill_imagenet "$stage" --root "$data" --manifest "$splits" \
      --output "$out/$branch" --mode "$mode" --checkpoint "$weights" --device "$device" "${extra[@]}" "$@"
    ;;
  block|mpc)
    branch="${1:-train}$suffix"
    extra=()
    if [[ "$stage" == block ]]; then extra+=(--first-block); fi
    python -u -m hattention.check_vit21k --student "$out/$branch" --imagenet-root "$data" \
      --splits "$splits/manifest.json" --device "$device" --output "$out/$stage-$branch" "${extra[@]}"
    ;;
  status)
    python - "$data" "$splits" "$out/${1:-train}" "$out/${1:-train}$suffix" <<'PY'
import json
from pathlib import Path
import sys
data, splits, probe, out = map(Path, sys.argv[1:])
def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}
download = read(data/'download.json')
if download:
    print('train shards', len(download['done']), '/', len(download['shards']), 'images', sum(download['done'].values()))
subset = read(data/'subset-download.json')
if subset:
    print('subset shards', len(subset['done']), '/', len(subset['shards']))
print('splits', read(splits/'manifest.json').get('sizes', 'not prepared'))
print('run', out)
teacher = read(probe/'teacher.json')
if teacher:
    print('teacher', teacher['selected'])
for tag in ('search', 'distill'):
    r = read(out/(tag+'.json'))
    if not r:
        continue
    print(tag, r['status'], 'completed epochs', len(r['epochs']))
    if 'initial' in r:
        print('initial top1', r['initial']['top1'], 'CE', r['initial']['loss'])
    for row in r['epochs']:
        print('epoch', row['epoch'], 'train', row['train'], row.get('validation', ''))
    if 'selection' in r:
        print('structure', r['selection']['costs'], 'alpha', r['selection']['alpha'])
report = read(out/'report.json')
if report:
    print(report['status'], 'selected', report['selected_epoch'], 'failures', report['audit']['failures'])
    for key in ('public', 'val', 'public_q17_inputs_weights', 'val_q17_inputs_weights'):
        row = report['audit'][key]
        print(key, {k:v for k,v in row.items() if k != 'sites'})
        if 'g2_rescale' in report['source']:
            sites = row['sites']
            for i in (0, 11):
                print(f'b{i}.gelu_input', sites[f'b{i}.gelu_input'])
            print('RSA min', min((v[0] for k,v in sites.items() if k.endswith('rsa.denominator')), default=None))
PY
    ;;
  *) echo "usage: bash run_imagenet.sh [pair|supervised|feature|feature-g2] weights|download|prepare|subset-download|subset-prepare|costs|smoke|teacher|search|distill|audit|all|status|block|mpc" >&2; exit 2 ;;
esac
