"""Two-sided MeZO on the ViTLite and CIFAR splits used for linear probing."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from hattention.distill_imagenet import save
from . import g2_lora
from .calibrate import emit
from .g2_fozo import SEEDS
from .g2_mezo import run_experiment
from .vitlite_lp import SPLITS, inputs

# Paired with the first seed of the five-epoch study. Only the common LR changes.
LR_ARMS = {'A': ('zo-sft', 1e-6), 'B': ('zo-sft', 3e-6),
           'C': ('zo-pt', 1e-5), 'D': ('zo-pt', 3e-5),
           'E': ('zo-lora', 1e-5), 'F': ('zo-lora', 3e-5)}
SELECTED = ('B', 'D', 'F')
DATASETS = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100'}


def default_rates(method):
    return (1e-5, 1e-4) if method == 'zo-sft' else (1e-4, 1e-3)


def base_config(args, meta, sizes, batch_size):
    method = args.method
    lr, sigma = default_rates(method)
    cfg = dict(format=g2_lora.VITLITE_FORMATS[method], dataset=args.dataset,
               meta=dict(meta, smoke=args.stage == 'smoke'), device=args.device,
               batch_size=batch_size, eval_batch=args.eval_batch, train_sizes=sizes,
               head_std=.001, lr=lr, head_lr=lr, sigma=sigma,
               public_head_used=False, official_test_read=False)
    if method == 'zo-pt':
        cfg.update(tokens=3, prompt_std=.05)
    elif method == 'zo-lora':
        cfg.update(rank=4, alpha=4.)
    return cfg


def config(args, meta, sizes):
    cfg = base_config(args, meta, sizes, 4)
    cfg['steps_per_epoch'] = sum(math.ceil(n/4) for n in sizes)
    if getattr(args, 'arm', None):
        arm_method, lr = LR_ARMS[args.arm]
        if arm_method != args.method or (args.dataset == 'cifar100' and args.arm not in SELECTED):
            raise ValueError(f'Unexpected arm {args.arm} for {args.dataset} {args.method}')
        # 10,002 = 6 * 1,667, so validation windows end exactly on epoch boundaries.
        cfg.update(arm=args.arm, lr=lr, head_lr=lr, eval_interval=cfg['steps_per_epoch']//6)
    return cfg


def schedule(stage, steps_per_epoch, arm=None):
    if stage == 'smoke':
        return 2, SEEDS[:1], 'smoke_only'
    if arm and stage != 'confirm':
        return 2 * steps_per_epoch, SEEDS[:1], 'completed'
    if stage == 'pilot':
        return 1200, SEEDS[:1], 'pilot_only'
    return 5 * steps_per_epoch, SEEDS, 'completed'


def train_confirmation_seed(root, report, spec, base, data, seed):
    """Bootstrap once under the destination run lock. The sweep stays read-only."""
    checkpoint = root/f'{seed}.pt'
    if seed == SEEDS[0] and not checkpoint.exists() and not report['runs'].get(str(seed)):
        cfg = report['config']
        source = root.parent.parent/'train'/cfg['arm']
        pilot = json.loads((source/'report.json').read_text())
        rows = pilot['runs'].get(str(seed), [])
        target = 2 * cfg['steps_per_epoch']
        if (pilot['config'] != cfg or pilot['status'] != 'completed'
                or pilot['seeds'] != [seed] or pilot['target'] != target
                or not rows or rows[-1]['step'] != target
                or rows[-1]['train_samples'] != 2 * sum(cfg['train_sizes'])
                or rows[-1]['queries'] != 2 * target):
            raise ValueError(f'Expected a matching completed two-epoch run at {source}')
        state = torch.load(source/checkpoint.name, map_location='cpu', weights_only=True)
        if state['config'] != cfg or state['seed'] != seed or state['rows'] != rows:
            raise ValueError(f'Checkpoint differs from the two-epoch report at {source}')
        save(checkpoint, state)
        del state
        report['runs'][str(seed)] = rows
        g2_lora.log_progress(root, report)
        emit('resume_sweep', arm=cfg['arm'], seed=seed, step=target, source=str(source))
    g2_lora.train_seed(root, report, spec, base, data, seed)


def reference_runs(path, cfg, method):
    if not path.is_file():
        print(f'未找到同种子原报告，跳过配对 {path}')
        return {}
    old = json.loads(path.read_text())
    expected = {k: v for k, v in cfg.items() if k not in ('arm', 'eval_interval')}
    original_lr, _ = default_rates(method)
    expected.update(lr=original_lr, head_lr=original_lr)
    if old['config'] != expected:
        print('原报告的权重、数据或其他配置不匹配，跳过配对')
        return {}
    return old['runs']


def compare_reference(path, cfg, method, by_step):
    original_lr, _ = default_rates(method)
    runs = reference_runs(path, cfg, method)
    reference = {row['step']: row for row in runs.get(str(SEEDS[0]), [])}
    for epoch in (1, 2):
        step = epoch * cfg['steps_per_epoch']
        if step in by_step and step in reference:
            before, after = reference[step]['top1'], by_step[step]['top1']
            print(f'  第 {epoch} 轮 | 原 lr={original_lr:g} {before:.2%} → 当前 {after:.2%}'
                  f' | 同种子差 {100*(after-before):+.2f} pp')


def stability_line(row, method):
    group = {'zo-sft': 'backbone', 'zo-pt': 'prompt', 'zo-lora': 'lora'}[method]
    line = (f"ΔL2 {group}/头 {row[group+'_delta_l2']:.5g}/{row['head_delta_l2']:.5g}"
            f" | 较初始新增越界 {len(row['new_failures'])}")
    if 'coefficient' in row:
        c = row['coefficient']
        line += (f" | 近 {c['count']} 步 c RMS {c['rms']:.4g}"
                 f" | 最大 |c| {c['max_abs']:.4g} @ {c['max_abs_step']}")
    return line


def lr_summary(report, method, reference=None):
    cfg, seed = report['config'], SEEDS[0]
    rows = report['runs'].get(str(seed), [])
    print(f"{cfg['arm']} | ViTLite {DATASETS[cfg['dataset']]} {method} | {report['status']} | 种子 {seed}"
          f" | BS={cfg['batch_size']} | lr=head_lr={cfg['lr']:g} | σ={cfg['sigma']:g}"
          f" | 已验证 {rows[-1]['step'] if rows else '暂无'} / {report['target']} 步")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    if not rows:
        return
    first = next((row for row in rows if row['new_failures']), None)
    observed = f"{first['step']} 步 {first['new_failures'][:5]}" if first else '未见'
    print(f"  初始越界 {rows[0]['failures']} | 首次观测到新增越界 {observed}")
    if 'queries' in rows[-1]:
        print(f"  已验证至累计样本 {rows[-1]['train_samples']} | 训练批前向 {rows[-1]['queries']}"
              f" | 较初始 {rows[-1]['gain_pp']:+.2f} pp")
    by_step = {row['step']: row for row in rows}
    for row in rows:
        print(f"  {row['step']:5d} 步 | Top-1 {row['top1']:.2%} CE {row['loss']:.6f}"
              f" | {stability_line(row, method)}")
    if reference and not cfg['meta']['smoke']:
        compare_reference(reference/method/'report.json', cfg, method, by_step)


def confirmation_summary(report, method, reference=None):
    cfg, target = report['config'], report['target']
    epoch = cfg['steps_per_epoch']
    if target != 5 * epoch or report['seeds'] != list(SEEDS):
        raise ValueError('Expected a five-epoch, three-seed confirmation')
    print(f"{cfg['arm']} | ViTLite {DATASETS[cfg['dataset']]} {method} | {report['status']} | BS={cfg['batch_size']}"
          f" | lr=head_lr={cfg['lr']:g} | σ={cfg['sigma']:g} | 每种子目标 {target} 步")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    by_epoch = {}
    for seed in SEEDS:
        rows = report['runs'].get(str(seed), [])
        if not rows:
            print(f'{seed} | 等待首次验证')
            continue
        last = rows[-1]
        first = next((r['step'] for r in rows if r['new_failures']), '未见')
        print(f"{seed} | 已保存 {last['step']} 步 | {rows[0]['top1']:.2%} → {last['top1']:.2%}"
              f" | CE {last['loss']:.6f} | 初始越界 {rows[0]['failures']}"
              f" | 首次观测到新增越界 {first}")
        print('  ' + stability_line(last, method))
        for row in rows:
            if row['step'] % epoch == 0:
                by_epoch.setdefault(row['step']//epoch, {})[seed] = row
    for index, scores in sorted(by_epoch.items()):
        acc = [row['top1'] for row in scores.values()]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        ce = statistics.mean(row['loss'] for row in scores.values())
        print(f"  第 {index} 轮 | n={len(acc)} | Top-1 {statistics.mean(acc):.2%}{spread}"
              f" | CE {ce:.6f} | 新增越界种子数 {sum(bool(r['new_failures']) for r in scores.values())}")
    final = by_epoch.get(5, {})
    if len(final) != len(SEEDS):
        return
    fresh = statistics.mean(final[s]['top1'] for s in SEEDS[1:])
    label = '未参与选参的两个种子' if cfg['dataset'] == 'cifar10' else '未参与预实验的两个种子'
    print(f'  {label} | 第 5 轮平均 Top-1 {fresh:.2%}')
    if reference:
        old = reference_runs(reference/method/'report.json', cfg, method)
        before = {seed: r['top1'] for seed in SEEDS for r in old.get(str(seed), [])
                  if r['step'] == target}
        if len(before) == len(SEEDS):
            gains = [100 * (final[s]['top1'] - before[s]) for s in SEEDS]
            print(f'  第 5 轮较原学习率 {statistics.mean(gains):+.2f} pp'
                  f' | 同种子差 {[round(g, 2) for g in gains]} pp')


@torch.no_grad()
def run(args):
    smoke = args.stage == 'smoke'
    arm = getattr(args, 'arm', None)
    confirm = args.stage in ('confirm', 'confirm-status')
    phase = 'confirm' if confirm else 'smoke' if smoke else 'train'
    root = args.output/args.dataset/phase/(arm or args.method)

    def show(report):
        if confirm:
            confirmation_summary(report, args.method, args.reference)
        elif arm:
            lr_summary(report, args.method, args.reference)
        else:
            g2_lora.summary(report)

    if args.stage in ('status', 'confirm-status'):
        path = root/'report.json'
        if not path.exists():
            print(f'尚无预实验或正式报告 {path}')
            return
        report = json.loads(path.read_text())
        cfg = report['config']
        if (cfg['dataset'] != args.dataset or cfg['format'] != g2_lora.VITLITE_FORMATS[args.method]
                or cfg.get('arm') != arm or cfg['meta']['smoke']):
            raise ValueError(f'Unexpected ViTLite MeZO report {path}')
        show(report)
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    emit('loading_vitlite', dataset=args.dataset, method=args.method, device=args.device,
         student=str(args.fixed_student), output=str(root))
    spec, params, data, meta = inputs(args, smoke)
    sizes = [len(data[name]) for name in SPLITS[:-1]]
    if sizes != [13334, 13333, 13333] or len(data['val']) != (100 if smoke else 5000):
        raise ValueError('Unexpected ViTLite CIFAR training or validation split')
    cfg = config(args, meta, sizes)
    target, seeds, status = schedule(args.stage, cfg['steps_per_epoch'], arm)
    # Use the unscaled ViTLite coordinates for all three methods. The shared
    # trainer initializes the random head before sampling the joint direction.
    base = {k: v.to(args.device, dtype=torch.float32) for k, v in params.items()}
    emit('start', dataset=args.dataset, method=args.method, target=target, seeds=seeds,
         lr=cfg['lr'], sigma=cfg['sigma'], batch_size=cfg['batch_size'])
    report = run_experiment(root, spec, base, data, cfg, target, seeds, status,
                            trainer=train_confirmation_seed if confirm else g2_lora.train_seed)
    show(report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'pilot', 'run', 'status', 'confirm', 'confirm-status'))
    parser.add_argument('dataset', choices=DATASETS)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('method', nargs='?', choices=g2_lora.VITLITE_FORMATS)
    choice.add_argument('--arm', choices=LR_ARMS)
    parser.add_argument('--reference', type=Path, help='read-only original CIFAR train directory')
    for key in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    args = parser.parse_args(argv)
    if args.stage in ('confirm', 'confirm-status') and args.arm not in SELECTED:
        parser.error('Five-epoch confirmation requires --arm B, D or F')
    if args.arm:
        if args.dataset == 'cifar100' and args.arm not in SELECTED:
            parser.error('CIFAR-100 uses the selected learning rates B, D or F')
        if args.stage == 'pilot':
            parser.error('Use run for the two-epoch LR pilot')
        args.method = LR_ARMS[args.arm][0]
    if args.eval_batch < 1:
        parser.error('Provide a positive evaluation batch size')
    return args


if __name__ == '__main__':
    run(parse_args())
