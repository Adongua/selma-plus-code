"""Paired plaintext random-r4 FoT on the frozen feature-distilled G2 student."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps
from training.core import PlainAdam, ZOConfig, basis
from .calibrate import emit
from .data import digest
from .g2_cifar import cached_probe, prepare
from .grid_fot import evaluate, training_stream, two_queries


SEEDS = (20261107, 20261108, 20261109)


class ProbeOps(StudentOps):
    """Use the same FP64 public classifier as probe.json for both validation arms."""
    def __init__(self, params, cache):
        super().__init__(params, audit=True)
        self.weight, self.bias = cache['weight'], cache['bias']
        self.predictions = []

    def linear(self, x, name):
        if name == 'head':
            logits = torch.nn.functional.linear(x.cpu().double(), self.weight, self.bias)
            self.predictions.append(logits.argmax(1))
            return logits
        return super().linear(x, name)


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def show(report):
    base = report['initial']
    print(f"FoT random-r4 | {report['status']} | {base['samples']} 张验证图 | "
          f"无提示 {base['top1']:.2%} CE {base['loss']:.6f}")
    rows = {}
    for run in report['runs']:
        for row in run['observations']:
            rows.setdefault(row['step'], []).append(row)
        if run['observations']:
            last = run['observations'][-1]
            v = last['validation']
            print(f"{run['seed']} | 已保存 {last['step']} 步 | Top-1 {v['top1']:.2%} | "
                  f"CE {v['loss']:.6f} | 错→对 {v['wrong_to_correct']} | 对→错 {v['correct_to_wrong']} "
                  f"| 验证越界 {last['failures']}")
            if 'optimizer_audit' in last:
                stats = last['optimizer_audit']
                print(f"  最大 |c| {stats['max_abs_c']:.6g} | |c|>8 {stats['c_exceeded_steps']} 步 "
                      f"| 最大 |z| {stats['max_abs_z']:.6g} | |z|>8 {stats['z_exceeded_steps']} 步")
    if report.get('progress'):
        print('当前进度', report['progress'])
    if report.get('error'):
        print('异常', report['error'])
    for step, group in sorted(rows.items()):
        if len(group) != len(report['runs']):
            continue
        scores = [row['validation']['top1'] for row in group]
        mean = statistics.mean(scores)
        std = f' ± {statistics.stdev(scores):.2%}' if len(scores) > 1 else ''
        ce = statistics.mean(row['validation']['loss'] for row in group)
        gains = [round(100*(v-base['top1']), 3) for v in scores]
        print(f"{step:5d} 步 | 每种子样本 {group[0]['samples']} | 查询 {2*step} | "
              f"Top-1 {mean:.2%}{std} | CE {ce:.6f} | 较无提示 {100*(mean-base['top1']):+.3f} pp {gains}")


def restore(run, cfg):
    opt = PlainAdam(cfg)
    if run['observations']:
        row = run['observations'][-1]
        opt.step = row['step']
        for key in ('z', 'm', 'v'):
            value = torch.tensor(row['adam'][key], dtype=torch.float64)
            if value.shape != opt.z.shape or not torch.isfinite(value).all():
                raise ValueError('invalid saved FoT state')
            setattr(opt, key, value)
    return opt


def audited_update(opt, delta, u, stats):
    """Keep the unmodified FP64 update and count violations of the Q24 profile."""
    cfg = opt.config
    c = cfg.rank * delta / (2*cfg.sigma)
    z = opt.update(delta, u, enforce_bounds=False)
    for key, peak, bound in (('c', abs(c), cfg.c_bound), ('z', z.abs().max().item(), cfg.z_bound)):
        maximum, count = 'max_abs_'+key, key+'_exceeded_steps'
        stats[maximum] = max(stats.get(maximum, 0.), peak)
        stats[count] = stats.get(count, 0) + int(peak > bound)
        if peak > bound and stats[count] == 1:
            stats['first_'+key+'_step'] = opt.step
            emit('plaintext_bound_exceeded', seed=cfg.seed, step=opt.step, variable=key,
                 peak=peak, bound=bound)


def advance(a, spec, params, data, cache, reference, report, run, target, path):
    seed = run['seed']
    cfg = ZOConfig(**run['config'])
    opt = restore(run, cfg)
    if opt.step >= target:
        return
    matrix = basis(spec['patches']*spec['dim'], cfg)
    sha = fingerprint(matrix)
    if run.setdefault('basis_sha256', sha) != sha:
        raise ValueError('public basis changed on resume')
    matrix = matrix.to(a.device)
    stream = training_stream(data, a, seed, opt.step)
    ops = StudentOps(params)
    samples = run['observations'][-1]['samples'] if opt.step else 0
    stats = run['observations'][-1]['optimizer_audit'].copy() if opt.step else {}
    for step in range(opt.step+1, target+1):
        _, owner, x, y = next(stream)
        plus, minus, u = two_queries(spec, ops, matrix, opt, x.to(a.device), y.to(a.device))
        delta = plus-minus
        try:
            audited_update(opt, delta, u, stats)
        except ArithmeticError as exc:
            raise ArithmeticError(f'seed={seed} step={step} c={cfg.rank*delta/(2*cfg.sigma)}: {exc}') from exc
        samples += len(y)
        if step == 1 or step % 100 == 0 or step == target:
            report['progress'] = dict(seed=seed, step=step, samples=samples, owner=owner,
                                      queries=2*step, target=target, optimizer_audit=stats.copy())
            write_json(path, report)
            emit('training_progress', **report['progress'], mean_perturbed_ce=(plus+minus)/2)
    prompt = (matrix @ opt.z.to(a.device)).to(params['cls'].dtype)
    audit = ProbeOps(params, cache)
    val, _ = evaluate(spec, audit, data['val'], a, prompt, target, reference)
    row = dict(step=target, queries=2*target, samples=samples, validation=val,
               optimizer_audit=stats,
               gain_pp=100*(val['top1']-report['initial']['top1']),
               prompt_rms=prompt.square().mean().sqrt().item(),
               failures=audit.report()['failures'])
    run['observations'].append(dict(**row, adam={k: getattr(opt, k).tolist() for k in ('z', 'm', 'v')}))
    report.pop('progress', None)
    write_json(path, report)
    emit('step_evaluation', seed=seed, **row)


@torch.no_grad()
def panel(a, spec, params, data, cache, path, targets, seeds):
    # Use the original public Adam probe. Never start from a LOZO checkpoint.
    params = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    for k in ('weight', 'bias'):
        params['head.'+k] = cache[k].to(params['cls'])
    configs = [asdict(ZOConfig(rank=4, sigma=.1, lr=.03, epsilon=.01, seed=s)) for s in seeds]
    identity = dict(format='g2_cifar_fot_r4_v2', meta=cache['meta'], configs=configs,
                    optimizer_bounds='audit_only_fp64', mpc_validated=False,
                    probe_sha256=digest(a.output/'probe.pt'), batch_size=a.batch_size,
                    eval_batch_size=a.eval_batch_size, device=a.device, targets=targets)
    previous = json.loads(path.read_text()) if path.exists() else None
    if previous:
        if previous['identity'] != identity:
            raise ValueError('FoT checkpoint, data or settings changed')
        if previous['status'] == 'completed':
            return show(previous)
    zero = params['cls'].new_zeros(spec['patches'], spec['dim'])
    audit = ProbeOps(params, cache)
    initial, reference = evaluate(spec, audit, data['val'], a, zero, 0)
    features, labels = cache['val']
    if not torch.equal(labels, torch.as_tensor(data['val'].labels[list(data['val'].indices)])):
        raise ValueError('validation labels differ from the cached public probe')
    logits = torch.nn.functional.linear(features, cache['weight'], cache['bias'])
    if not torch.equal(logits.argmax(1), torch.cat(audit.predictions)):
        raise ValueError('zero-prompt predictions differ from the cached probe. Check device and eval batch.')
    emit('no_prompt', **initial)
    if previous:
        if previous['reference_sha256'] != fingerprint(reference) or previous['initial'] != initial:
            raise ValueError('baseline changed on resume')
        report = previous
        report.pop('error', None)
    else:
        report = dict(identity=identity, initial=initial, failures=audit.report()['failures'],
                      reference_sha256=fingerprint(reference),
                      runs=[dict(seed=c['seed'], config=c, observations=[]) for c in configs])
    report['status'] = 'running'
    write_json(path, report)
    try:
        for step in targets:
            for run in report['runs']:
                advance(a, spec, params, data, cache, reference, report, run, step, path)
            if step != targets[-1]:
                show(report)
    except ArithmeticError as exc:
        report.update(status='range_failure', error=str(exc))
        write_json(path, report)
        raise
    report['status'] = 'completed'
    write_json(path, report)
    show(report)


def run(a):
    smoke = a.stage == 'fot-smoke'
    small_probe = smoke and not (a.output / 'probe.pt').is_file()
    if small_probe:
        a.output = a.output / 'smoke'
    path = a.output / ('fot-r4-plaintext-smoke.json' if smoke else 'fot-r4-plaintext.json')
    if a.stage == 'fot-status':
        if not path.exists() and (a.output / 'fot-r4.json').exists():
            print('旧版严格限值实验，尚无新版明文记录')
            path = a.output / 'fot-r4.json'
        if not path.exists():
            print('尚无正式 FoT 验证记录', path)
            return
        return show(json.loads(path.read_text()))
    spec, params, data, meta = prepare(a, small_probe)
    cache = cached_probe(a.output, meta)
    if smoke:
        ids = list(data['val'].indices[:40])
        data['val'].indices = tuple(ids)
        cache['val'] = tuple(v[:40] for v in cache['val'])
        return panel(a, spec, params, data, cache, path, [2], SEEDS[:1])
    epoch = sum(math.ceil(len(data[f'party-{i}'])/a.batch_size) for i in range(3))
    panel(a, spec, params, data, cache, path, [400, 1200, 2400, 4800, 7200, epoch], SEEDS)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['fot', 'fot-smoke', 'fot-status'])
    for key in ('student', 'archive', 'splits', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--eval-batch', dest='eval_batch_size', type=int, default=16)
    p.set_defaults(batch_size=4)
    args = p.parse_args()
    if args.eval_batch_size < 1:
        p.error('eval batch size must be positive')
    run(args)
