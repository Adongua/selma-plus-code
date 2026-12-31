"""Fixed-step ViTLite MeZO on CIFAR-100 with 256 images per batch and the BS=4 preprocessing."""
import argparse
from functools import partial
import json
from pathlib import Path
import statistics

import torch

from . import g2_lora, vitlite_mezo
from .calibrate import emit
from .cifar100_mezo import FullBatchOrder, STEPS
from .g2_fozo import SEEDS
from .g2_mezo import run_experiment
from .vitlite_lp import SPLITS, inputs


STUDY = 'vitlite_cifar100_mezo_bs256_v1'
ARMS = {'A': ('zo-sft', 3e-6), 'B': ('zo-sft', 1e-5),
        'C': ('zo-pt', 3e-5), 'D': ('zo-lora', 3e-5)}
BS4_ARMS = {'A': 'B', 'C': 'D', 'D': 'F'}
# Bracket 40k and 80k examples without changing the batch size at evaluation.
EVAL_STEPS = [156, 157, 312, 313, 400, 500, 1200, 1250, 2500, 4800]


class ViTLiteBatches(FullBatchOrder):
    def __getitem__(self, index):
        owner, start, positions = self.positions(index)
        party = self.parties[owner]
        # sample() uses the same fixed 64x64 bicubic resize and normalization as LP.
        x, y = zip(*(party.sample(i) for i in positions))
        return 1 + start // len(party), owner, torch.stack(x), torch.tensor(y, dtype=torch.long)


def batch_stream(data, cfg, seed, completed, target):
    workers = 2 if cfg['device'] == 'cuda' else 0
    loader = torch.utils.data.DataLoader(
        ViTLiteBatches(data, seed, cfg['batch_size']), sampler=range(completed, target),
        batch_size=None, num_workers=workers, pin_memory=bool(workers),
        prefetch_factor=1 if workers else None)
    yield from loader


def config(args, meta, sizes):
    method, lr = ARMS[args.arm]
    cfg = vitlite_mezo.base_config(args, meta, sizes, 256)
    cfg.update(study=STUDY, arm=args.arm, method=method, lr=lr, head_lr=lr,
               sampling='round_robin_full_batches', eval_steps=EVAL_STEPS, eval_interval=1000)
    return cfg


def compare_bs4(report, directory):
    """Compare one seed on the original split, bracketing the BS=4 sample counts."""
    cfg = report['config']
    arm = BS4_ARMS.get(cfg['arm'])
    if not arm or not directory:
        return
    path = directory/arm/'report.json'
    if not path.is_file():
        return
    old = json.loads(path.read_text())
    expected = {k: v for k, v in cfg.items() if k not in ('study', 'method', 'sampling', 'eval_steps')}
    expected.update(arm=arm, batch_size=4, eval_interval=1667, steps_per_epoch=10002)
    if old['config'] != expected:
        print('BS=4 报告的权重、划分或配置不匹配，跳过对照')
        return
    seed = str(SEEDS[0])
    current = {r['step']: r for r in report['runs'].get(seed, [])}
    for r in old['runs'].get(seed, []):
        if r['train_samples'] not in (40000, 80000):
            continue
        lower = r['train_samples'] // cfg['batch_size']
        if lower in current and lower+1 in current:
            pair = ' / '.join(f"{current[i]['train_samples']} 张次 {current[i]['top1']:.2%}"
                              for i in (lower, lower+1))
            print(f"  种子 {seed} | BS=4 {r['train_samples']} 张次 {r['top1']:.2%} | BS=256 {pair}")


def summary(report):
    cfg = report['config']
    print(f"{cfg['arm']} | ViTLite CIFAR-100 {cfg['method']} | {report['status']}"
          f" | BS={cfg['batch_size']} | lr=head_lr={cfg['lr']:g} | σ={cfg['sigma']:g}"
          f" | 每种子目标 {report['target']} 步 | 种子 {report['seeds']}")
    if 'peak_allocated_mib' in report:
        print(f"PyTorch 峰值已分配显存 {report['peak_allocated_mib']} MiB")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    by_step = {}
    for seed, rows in report['runs'].items():
        if not rows:
            continue
        last = rows[-1]
        first = next((r['step'] for r in rows if r['new_failures']), '未见')
        print(f"{seed} | 已保存 {last['step']} 步 | Top-1 {rows[0]['top1']:.2%} → {last['top1']:.2%}"
              f" | CE {last['loss']:.6f} | 初始越界 {rows[0]['failures']}"
              f" | 首次观测到新增越界 {first} | 当前越界 {last['failures']}")
        print('  ' + vitlite_mezo.stability_line(last, cfg['method']))
        for row in rows:
            by_step.setdefault(row['step'], []).append(row)
    for step, rows in sorted(by_step.items()):
        acc = [r['top1'] for r in rows]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        print(f"  {step:5d} 步 | n={len(rows)} | 每种子样本 {rows[0]['train_samples']}"
              f" | 训练批前向 {rows[0]['queries']} | Top-1 {statistics.mean(acc):.2%}{spread}"
              f" | CE {statistics.mean(r['loss'] for r in rows):.6f}"
              f" | 新增越界种子数 {sum(bool(r['new_failures']) for r in rows)}")


@torch.no_grad()
def run(args):
    smoke = args.stage == 'smoke'
    root = args.output/('smoke' if smoke else 'train')/args.arm
    if args.stage == 'status':
        path = root/'report.json'
        if not path.exists():
            print(f'尚无预实验或正式报告 {path}')
            return
        report = json.loads(path.read_text())
        cfg = report['config']
        if (cfg.get('study') != STUDY or cfg['arm'] != args.arm or cfg['meta']['smoke']
                or cfg['dataset'] != 'cifar100' or cfg['batch_size'] != 256):
            raise ValueError(f'Unexpected ViTLite batch report {path}')
        summary(report)
        compare_bs4(report, args.reference)
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    emit('loading_vitlite', dataset=args.dataset, arm=args.arm, student=str(args.fixed_student))
    spec, params, data, meta = inputs(args, smoke)
    sizes = [len(data[name]) for name in SPLITS[:-1]]
    if (spec['classes'] != 100 or sizes != [13334, 13333, 13333]
            or len(data['val']) != (100 if smoke else 5000)):
        raise ValueError('Unexpected ViTLite CIFAR-100 split or class count')
    cfg = config(args, meta, sizes)
    base = {k: v.to(args.device, dtype=torch.float32) for k, v in params.items()}
    seeds = SEEDS if args.stage == 'confirm' else SEEDS[:1]
    target = STEPS['run' if args.stage == 'confirm' else args.stage]
    status = {'smoke': 'smoke_only', 'pilot': 'pilot_only'}.get(args.stage, 'completed')
    emit('start', method=cfg['method'], arm=args.arm, batch_size=cfg['batch_size'], target=target,
         seeds=seeds, lr=cfg['lr'], sigma=cfg['sigma'], output=str(root))
    report = run_experiment(root, spec, base, data, cfg, target, seeds, status,
                            trainer=partial(g2_lora.train_seed, stream_factory=batch_stream))
    summary(report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*STEPS, 'confirm', 'status'])
    parser.add_argument('dataset', choices=['cifar100'])
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--reference', type=Path, help='read-only BS=4 CIFAR-100 pilot directory')
    for key in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    args = parser.parse_args(argv)
    args.method = ARMS[args.arm][0]
    if args.eval_batch < 1:
        parser.error('Provide a positive evaluation batch size')
    return args


if __name__ == '__main__':
    run(parse_args())
