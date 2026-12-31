"""Two-sided MeZO on the ViTLite and CIFAR splits used for linear probing."""
import argparse
import json
import math
from pathlib import Path

import torch

from . import g2_lora
from .calibrate import emit
from .g2_fozo import SEEDS
from .g2_mezo import run_experiment
from .vitlite_lp import SPLITS, inputs

# Paired with the first seed of the five-epoch study. Only the common LR changes.
LR_ARMS = {'A': ('zo-sft', 1e-6), 'B': ('zo-sft', 3e-6),
           'C': ('zo-pt', 1e-5), 'D': ('zo-pt', 3e-5),
           'E': ('zo-lora', 1e-5), 'F': ('zo-lora', 3e-5)}


def default_rates(method):
    return (1e-5, 1e-4) if method == 'zo-sft' else (1e-4, 1e-3)


def config(args, meta, sizes):
    method = args.method
    lr, sigma = default_rates(method)
    cfg = dict(format=g2_lora.VITLITE_FORMATS[method], dataset=args.dataset,
               meta=dict(meta, smoke=args.stage == 'smoke'), device=args.device,
               batch_size=4, eval_batch=args.eval_batch, train_sizes=sizes,
               steps_per_epoch=sum(math.ceil(n/4) for n in sizes),
               head_std=.001, lr=lr, head_lr=lr, sigma=sigma,
               public_head_used=False, official_test_read=False)
    if method == 'zo-pt':
        cfg.update(tokens=3, prompt_std=.05)
    elif method == 'zo-lora':
        cfg.update(rank=4, alpha=4.)
    if getattr(args, 'arm', None):
        _, lr = LR_ARMS[args.arm]
        # 10,002 = 6 * 1,667, so validation windows end exactly on epoch boundaries.
        cfg.update(arm=args.arm, lr=lr, head_lr=lr, eval_interval=cfg['steps_per_epoch']//6)
    return cfg


def schedule(stage, steps_per_epoch, arm=None):
    if stage == 'smoke':
        return 2, SEEDS[:1], 'smoke_only'
    if arm:
        return 2 * steps_per_epoch, SEEDS[:1], 'completed'
    if stage == 'pilot':
        return 1200, SEEDS[:1], 'pilot_only'
    return 5 * steps_per_epoch, SEEDS, 'completed'


def compare_reference(path, cfg, method, by_step):
    if not path.is_file():
        print(f'未找到同种子原报告，跳过配对 {path}')
        return
    old = json.loads(path.read_text())
    expected = {k: v for k, v in cfg.items() if k not in ('arm', 'eval_interval')}
    original_lr, _ = default_rates(method)
    expected.update(lr=original_lr, head_lr=original_lr)
    if old['config'] != expected:
        print('原报告的权重、数据或其他配置不匹配，跳过配对')
        return
    reference = {row['step']: row for row in old['runs'].get(str(SEEDS[0]), [])}
    for epoch in (1, 2):
        step = epoch * cfg['steps_per_epoch']
        if step in by_step and step in reference:
            before, after = reference[step]['top1'], by_step[step]['top1']
            print(f'  第 {epoch} 轮 | 原 lr={original_lr:g} {before:.2%} → 当前 {after:.2%}'
                  f' | 同种子差 {100*(after-before):+.2f} pp')


def lr_summary(report, method, reference=None):
    cfg, seed = report['config'], SEEDS[0]
    rows = report['runs'].get(str(seed), [])
    print(f"{cfg['arm']} | ViTLite CIFAR-10 {method} | {report['status']} | 种子 {seed}"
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
    group = {'zo-sft': 'backbone', 'zo-pt': 'prompt', 'zo-lora': 'lora'}[method]
    by_step = {row['step']: row for row in rows}
    for row in rows:
        line = (f"  {row['step']:5d} 步 | Top-1 {row['top1']:.2%} CE {row['loss']:.6f}"
                f" | ΔL2 {group}/头 {row[group+'_delta_l2']:.5g}/{row['head_delta_l2']:.5g}"
                f" | 较初始新增越界 {len(row['new_failures'])}")
        if 'coefficient' in row:
            c = row['coefficient']
            line += (f" | 近 {c['count']} 步 c RMS {c['rms']:.4g}"
                     f" | 最大 |c| {c['max_abs']:.4g} @ {c['max_abs_step']}")
        print(line)
    if reference and not cfg['meta']['smoke']:
        compare_reference(reference/method/'report.json', cfg, method, by_step)


@torch.no_grad()
def run(args):
    smoke = args.stage == 'smoke'
    arm = getattr(args, 'arm', None)
    root = args.output/args.dataset/('smoke' if smoke else 'train')/(arm or args.method)

    def show(report):
        if arm:
            lr_summary(report, args.method, args.reference)
        else:
            g2_lora.summary(report)

    if args.stage == 'status':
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
                            trainer=g2_lora.train_seed)
    show(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'pilot', 'run', 'status'))
    parser.add_argument('dataset', choices=('cifar10', 'cifar100'))
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('method', nargs='?', choices=g2_lora.VITLITE_FORMATS)
    choice.add_argument('--arm', choices=LR_ARMS)
    parser.add_argument('--reference', type=Path, help='read-only original CIFAR-10 train directory')
    for key in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    args = parser.parse_args()
    if args.arm:
        if args.dataset != 'cifar10' or args.stage == 'pilot':
            parser.error('LR arms support only CIFAR-10 smoke, run and status')
        args.method = LR_ARMS[args.arm][0]
    if args.eval_batch < 1:
        parser.error('Provide a positive evaluation batch size')
    run(args)
