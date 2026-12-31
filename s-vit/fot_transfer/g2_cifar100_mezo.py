"""Large-batch G2 ViT-B/16 MeZO on CIFAR-100 and Tiny-ImageNet-200."""
import argparse
import json
from pathlib import Path
import statistics

import torch

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from . import g2_lora
from .calibrate import emit
from .cifar100_mezo import MILESTONES, STEPS as ORIGINAL_STEPS, train_steps
from .full_zo import Directions
from .full_zo_study import delta_norms
from .g2_cifar import ScaledDirections, prepare
from .g2_fozo import SEEDS
from .g2_mezo import restore_seed, run_experiment


STUDY = 'g2_cifar100_mezo_v1'
STUDIES = {'cifar100': STUDY, 'tiny-imagenet': 'g2_tiny_imagenet_mezo_v1'}
NAMES = {STUDY: 'CIFAR-100', STUDIES['tiny-imagenet']: 'Tiny-ImageNet'}
STEPS = dict(ORIGINAL_STEPS, confirm=ORIGINAL_STEPS['run'])
ARMS = {'A': ('ZO-SFT', 1e-5), 'B': ('ZO-SFT', 1e-4),
        'C': ('ZO-PT', 1e-4), 'D': ('ZO-LoRA', 1e-4)}


def config(arm, meta, device, dataset='cifar100'):
    method, lr = ARMS[arm]
    cfg = dict(study=STUDIES[dataset], arm=arm, method=method, meta=meta, device=device,
               batch_size=2 if meta['smoke'] and device == 'cpu' else 256, eval_batch=64,
               sigma=.001, lr=lr, head_lr=lr, head_std=0., head_init='zeros',
               augmentation='RandomResizedCrop(224,scale=(.05,1),ratio=(3/4,4/3))',
               sampling='round_robin_full_batches')
    if method == 'ZO-SFT':
        cfg.update(format=g2_lora.MEZO_SFT_FORMAT, group='backbone')
    elif method == 'ZO-PT':
        cfg.update(format=g2_lora.MEZO_PT_FORMAT, group='prompt', tokens=3, prompt_std=.05)
    else:
        cfg.update(format=g2_lora.MEZO_FORMAT, group='lora', rank=4, alpha=4)
    return cfg


def initial_params(spec, base, cfg, seed):
    if cfg['group'] == 'backbone':
        return base
    return {k: v.detach() for k, v in g2_lora.initialize_trainable(spec, cfg, seed).items()}


@torch.no_grad()
def train_seed(root, report, spec, base, data, seed):
    cfg = report['config']
    initial = initial_params(spec, base, cfg, seed)
    # mezo_step replaces entries in this dict. Leave the reference tensors intact.
    checkpoint, rows, params = restore_seed(root, report, dict(initial), seed)
    sampler = (ScaledDirections('mezo', seed, cfg['meta']['residual_scale'])
               if cfg['group'] == 'backbone' else Directions('mezo', seed, 1, 1))

    def advance(step, x, y):
        stats = g2_lora.mezo_step(spec, base, params, cfg, sampler, step, x, y)
        return stats['plus'], stats['minus'], stats['coefficient']

    def record(step):
        score = g2_lora.evaluate(spec, base, params, data['val'], cfg)
        if cfg['device'] == 'cuda':
            report['peak_allocated_mib'] = max(report.get('peak_allocated_mib', 0),
                                               round(torch.cuda.max_memory_allocated()/2**20, 1))
        delta = delta_norms(params, initial)
        if cfg['group'] != 'backbone':
            delta[cfg['group']] = delta.pop('backbone')
        samples = step * cfg['batch_size']
        row = dict(step=step, queries=2*step, train_samples=samples, image_forwards=2*samples,
                   delta_l2=delta, **score)
        rows.append(row)
        save(checkpoint, dict(config=cfg, seed=seed, rows=rows, params=params))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('step_evaluation', arm=cfg['arm'], seed=seed, **row)

    train_steps(root, report, data, seed, rows, advance, record)


def summary(report):
    cfg = report['config']
    print(f"{cfg['arm']} | G2 ViT-B/16 {NAMES[cfg['study']]} {cfg['method']} | {report['status']} "
          f"| BS={cfg['batch_size']} | lr={cfg['lr']:g} | σ={cfg['sigma']:g} "
          f"| 目标 {report['target']} 步 | 种子 {report['seeds']}")
    if 'peak_allocated_mib' in report:
        print(f"PyTorch 峰值已分配显存 {report['peak_allocated_mib']} MiB")
    for key in ('error', 'progress'):
        if key in report:
            print(key, report[key])
    by_step = {}
    for seed, rows in report['runs'].items():
        if not rows:
            continue
        last = rows[-1]
        print(f"{seed} | 已保存 {last['step']} 步 | Top-1 {last['top1']:.2%} "
              f"| CE {last['loss']:.6f} | Δ L2 {last['delta_l2']} "
              f"| 初始越界 {rows[0]['failures']} | 当前越界 {last['failures']}")
        for row in rows:
            by_step.setdefault(row['step'], []).append(row)
    last_step = max(by_step, default=0)
    for step, rows in sorted(by_step.items()):
        if step not in MILESTONES and step != last_step:
            continue
        acc = [r['top1'] for r in rows]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        print(f"  {step:5d} 步 | n={len(rows)} | 每种子样本 {rows[0]['train_samples']} "
              f"| 批前向 {rows[0]['queries']} | Top-1 {statistics.mean(acc):.2%}{spread} "
              f"| CE {statistics.mean(r['loss'] for r in rows):.6f} "
              f"| 越界种子数 {sum(bool(r['failures']) for r in rows)}")


def run(a):
    smoke = a.stage == 'smoke'
    root = a.output/('smoke' if smoke else 'train')/a.arm
    if a.stage == 'status':
        path = root/'report.json'
        if not path.exists():
            print(f'{a.arm} 尚无正式报告 {path}')
            return
        report = json.loads(path.read_text())
        if report['config'].get('study') != STUDIES[a.dataset] or report['config']['arm'] != a.arm:
            raise ValueError(f'Unexpected G2 MeZO report {path}')
        summary(report)
        return

    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    if a.dataset == 'tiny-imagenet':
        from .tiny_imagenet import prepare_tiny
        spec, params, data, meta = prepare_tiny(a, smoke)
        classes, expected = 200, [26667, 26667, 26666, 200 if smoke else 10000]
    else:
        spec, params, data, meta = prepare(a, smoke, dataset='cifar100')
        classes, expected = 100, [13334, 13333, 13333, 100 if smoke else 5000]
    if spec['classes'] != classes:
        raise ValueError(f'Expected {classes} classes for {a.dataset}')
    if any(torch.count_nonzero(params['head.'+k]) for k in ('weight', 'bias')):
        raise ValueError('Expected a zero-initialized classifier')
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if sizes + [len(data['val'])] != expected:
        raise ValueError(f'Unexpected {a.dataset} split')
    base = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    del params
    cfg = config(a.arm, meta, a.device, a.dataset)
    cfg['train_sizes'] = sizes
    cfg['parameters'] = sum(v.numel() for v in initial_params(spec, base, cfg, SEEDS[0]).values())
    seeds = SEEDS if a.stage == 'confirm' else SEEDS[:1]
    emit('start', dataset=a.dataset, arm=a.arm, method=cfg['method'], steps=STEPS[a.stage], seeds=seeds,
         batch_size=cfg['batch_size'], lr=cfg['lr'], parameters=cfg['parameters'], path=str(root))
    status = {'smoke': 'smoke_only', 'pilot': 'pilot_only'}.get(a.stage, 'completed')
    report = run_experiment(root, spec, base, data, cfg, STEPS[a.stage], seeds, status,
                            trainer=train_seed)
    summary(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*STEPS, 'status'])
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--dataset', choices=STUDIES, default='cifar100')
    for key in ('archive', 'splits', 'student', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run(parser.parse_args())
