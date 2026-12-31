"""Plaintext full-model MeZO-style SGD on G2 CIFAR with a fresh random head."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps
from .calibrate import emit
from .full_zo import update
from .full_zo_study import delta_norms
from .g2_cifar import ScaledDirections, extract, metrics, prepare, transfer_steps
from .g2_fozo import SEEDS, initialize
from .grid_fot import training_stream


def evaluation_due(step, target, cfg):
    return (step == target or step in cfg.get('eval_steps', (400, 1200, 4800))
            or ('steps_per_epoch' in cfg and step % cfg['steps_per_epoch'] == 0)
            or ('eval_interval' in cfg and step % cfg['eval_interval'] == 0))


def parameter_norms(initial):
    groups = {'head': [], 'backbone': []}
    for key, p in initial.items():
        group = 'head' if key.startswith('head.') else 'backbone'
        groups[group].append(torch.linalg.vector_norm(p))
    return {k: torch.linalg.vector_norm(torch.stack(v)).item() for k, v in groups.items()}


def coefficient_stats(coefficients):
    return dict(count=len(coefficients), mean=statistics.mean(coefficients),
                mean_abs=statistics.mean(map(abs, coefficients)),
                max_abs=max(map(abs, coefficients)),
                rms=math.sqrt(statistics.mean(c*c for c in coefficients)))


def diagnostics(row, initial_norms, coefficients, ranges):
    # Windows span the updates since the previous stored validation, including short tails.
    row['relative_l2'] = {group: value / initial_norms[group]
                          for group, value in row['delta_l2'].items()}
    row['sites'] = {k: v for k, v in ranges['sites'].items()
                    if k.endswith(('.rsa.denominator', '.gelu_input'))}
    if coefficients:
        row['coefficient'] = coefficient_stats(coefficients)


def summary(report):
    cfg = report['config']
    name = 'CIFAR-100' if cfg.get('dataset') == 'cifar100' else 'CIFAR-10'
    print(f"{name} full MeZO | {report['status']} | BS={cfg['batch_size']} "
          f"| lr={cfg['lr']:g} | sigma={cfg['sigma']:g} | 目标 {report['target']} 步")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    by_step = {}
    for seed, rows in sorted(report['runs'].items()):
        if not rows:
            continue
        last = rows[-1]
        print(f"{seed} | 已保存 {last['step']} 步 | {rows[0]['top1']:.2%} → {last['top1']:.2%} "
              f"| CE {last['loss']:.6f} | Δ L2 {last['delta_l2']} | 验证越界 {last['failures']}")
        for row in rows:
            by_step.setdefault(row['step'], []).append(row)
    for step, rows in sorted(by_step.items()):
        acc = [r['top1'] for r in rows]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        print(f"{step:5d} 步 | n={len(rows)} | 每种子样本 {rows[0]['train_samples']} "
              f"| 训练查询 {2*step} | Top-1 {statistics.mean(acc):.2%}{spread} "
              f"| CE {statistics.mean(r['loss'] for r in rows):.6f} "
              f"| 较初始 {statistics.mean(r['gain_pp'] for r in rows):+.3f} pp")


def restore_seed(root, report, initial, seed):
    cfg = report['config']
    checkpoint = root/f'{seed}.pt'
    rows = report['runs'].setdefault(str(seed), [])
    if checkpoint.exists() and not cfg['meta'].get('smoke', False):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['config'] != cfg or state['seed'] != seed or state['rows'][:len(rows)] != rows:
            raise ValueError('Incompatible MeZO checkpoint')
        rows = report['runs'][str(seed)] = state['rows']
        params = {k: v.to(cfg['device']) for k, v in state['params'].items()}
        del state
    elif rows:
        raise FileNotFoundError(checkpoint)
    else:
        params = initial
    return checkpoint, rows, params


@torch.no_grad()
def train_seed(root, report, spec, base, data, seed):
    cfg, target = report['config'], report['target']
    device = cfg['device']
    head = initialize(spec, dict(head_std=cfg['head_std'], tokens=3, prompt_std=0.),
                      seed, device)['fozo_head']
    initial = {**base, **{'head.'+k: v for k, v in head.items()}}
    checkpoint, rows, params = restore_seed(root, report, initial, seed)
    ops = StudentOps(params)
    sampler = ScaledDirections('mezo', seed, cfg['meta']['residual_scale'])
    zero = base['cls'].new_zeros(spec['patches'], spec['dim'])
    completed = rows[-1]['step'] if rows else 0
    samples = rows[-1]['train_samples'] if rows else 0
    stream = training_stream(data, SimpleNamespace(batch_size=cfg['batch_size']), seed, completed)
    initial_norms = parameter_norms(initial) if 'eval_interval' in cfg else None
    coefficients = []
    for step in range(completed+1 if rows else 0, target+1):
        if step:
            _, owner, x, y = next(stream)
            plus, minus, c = update(spec, ops, x.to(device), y.to(device), zero,
                                    sampler, step, cfg['sigma'], cfg['lr'], head_lr=cfg.get('head_lr'))
            if initial_norms is not None:
                coefficients.append(c)
            samples += len(y)
            if step == 1 or step % 100 == 0:
                progress = dict(seed=seed, step=step, owner=owner, queries=2*step,
                                train_samples=samples, plus=plus, minus=minus, coefficient=c)
                emit('training_progress', **progress)
                report['progress'] = progress
                write_json(root/'report.json', report)
            if not evaluation_due(step, target, cfg):
                continue
        val, ranges = extract(spec, ops.params, data['val'], cfg['eval_batch'], 'val')
        score = metrics(ops.params, val)
        if not math.isfinite(score['loss']):
            raise ArithmeticError(f'Nonfinite validation CE at step {step}')
        gain = 100*(score['top1']-rows[0]['top1']) if rows else 0.
        row = dict(step=step, train_samples=samples, queries=2*step, **score, gain_pp=gain,
                   delta_l2=delta_norms(ops.params, initial), failures=ranges['failures'])
        if initial_norms is not None:
            diagnostics(row, initial_norms, coefficients, ranges)
            coefficients.clear()
        rows.append(row)
        save(checkpoint, dict(config=cfg, seed=seed, rows=rows, params=ops.params))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('step_evaluation', seed=seed, **row)


def inputs(a, smoke):
    torch.set_float32_matmul_precision('highest')
    dataset = getattr(a, 'dataset', 'cifar10')  # group-rate diagnostics are CIFAR-10 only
    spec, params, data, meta = prepare(a, smoke, dataset=dataset)
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if not smoke and sizes + [len(data['val'])] != [13334, 13333, 13333, 5000]:
        raise ValueError('Unexpected train/validation split')
    base = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    cfg = dict(meta=meta, device=a.device, batch_size=4, head_std=.001, eval_batch=a.eval_batch,
               steps_per_epoch=sum(math.ceil(n/4) for n in sizes))
    if dataset == 'cifar100':
        cfg['dataset'] = dataset
    return spec, base, data, cfg


def run_experiment(root, spec, base, data, cfg, target, seeds, final_status, *, trainer=None):
    path = root/'report.json'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = dict(config=cfg, runs={})
        if final_status != 'smoke_only' and path.exists():
            report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError(f'Incompatible MeZO run at {path}. Use a separate output directory.')
        # A confirmation may add seeds without increasing the per-seed step budget.
        # Never downgrade an ongoing confirmation when a shorter command is repeated.
        previous = report.get('seeds', [])
        seeds = list(seeds)
        if report.get('target', 0) > target:
            return report
        if len(previous) > len(seeds) and previous[:len(seeds)] == seeds:
            if report['target'] != target:
                raise ValueError('Cannot increase the step budget while removing seeds')
            return report
        if previous != seeds[:len(previous)]:
            raise ValueError('Incompatible MeZO seed order')
        if (report.get('target') == target and previous == seeds
                and report.get('status') in ('completed', 'pilot_only')):
            return report
        report.update(status='running', target=target, seeds=seeds)
        report.pop('error', None)
        report.pop('progress', None)
        write_json(path, report)
        try:
            for seed in seeds:
                rows = report['runs'].get(str(seed))
                if rows and rows[-1]['step'] == target:
                    continue
                (trainer or train_seed)(root, report, spec, base, data, seed)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          error=repr(exc))
            write_json(path, report)
            raise
        report['status'] = final_status
        write_json(path, report)
        return report


def run(a):
    smoke = a.stage == 'mezo-smoke'
    root = a.output/('mezo-smoke-v1' if smoke else 'mezo-full-v1')
    path = root/'report.json'
    if a.stage == 'mezo-status':
        if path.exists():
            report = json.loads(path.read_text())
            if report['config'].get('dataset', 'cifar10') != a.dataset:
                raise ValueError(f'Dataset mismatch in {path}')
            summary(report)
        else:
            print(f'未找到正式报告 {path}')
        return
    spec, base, data, cfg = inputs(a, smoke)
    cfg.update(format='g2_mezo_v1', lr=a.lr, sigma=a.sigma)
    target = transfer_steps(cfg['steps_per_epoch'], dataset=a.dataset, smoke=smoke, pilot=a.pilot)
    seeds = SEEDS[:1] if smoke or a.pilot else SEEDS
    status = 'smoke_only' if smoke else 'pilot_only' if a.pilot else 'completed'
    summary(run_experiment(root, spec, base, data, cfg, target, seeds, status))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['mezo', 'mezo-smoke', 'mezo-status'])
    for key in ('student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--dataset', choices=['cifar10', 'cifar100'], default='cifar10')
    parser.add_argument('--pilot', action='store_true', help='one seed, 1200 steps on CIFAR-10 or one epoch on CIFAR-100')
    parser.add_argument('--sigma', type=float, default=1e-4)
    parser.add_argument('--lr', type=float, default=1e-7)
    args = parser.parse_args()
    if args.eval_batch < 1 or not all(0 < v < math.inf for v in (args.sigma, args.lr)):
        parser.error('eval batch, sigma and lr must be positive and finite')
    run(args)
