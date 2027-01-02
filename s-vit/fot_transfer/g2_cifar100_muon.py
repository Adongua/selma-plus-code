"""Single-GPU CIFAR-100 comparisons of full-parameter ZO-Muon on the G2 student."""
import argparse
from functools import partial
import importlib.util
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.rescale_imagenet import SCALES
from hattention.vit21k import StudentOps, classify, is_residual
from .calibrate import emit
from .cifar100_mezo import SEED, TrainBatches, validate
from .data import digest
from .full_zo_study import delta_norms
from .g2_cifar import prepare
from .g2_mezo import run_experiment
from .vit21k_probe import VIT_ROOT

STUDY = 'g2_cifar100_zo_muon_v1'
QS = (1, 4, 8, 16)
UPDATES = 100
BUDGET = math.lcm(*(q+1 for q in QS))
RUN_QS = (4, 8, 16)
RUN_UPDATES = 1000
RUN_BUDGET = 15300
EXTEND_QS = (8, 16)
EXTEND_BUDGETS = (30600, 61200)
OPTIMIZER = VIT_ROOT/'zo_optimizer.py'


def limits(extended):
    return (RUN_UPDATES, RUN_BUDGET) if extended else (UPDATES, BUDGET)


def query_step(q, budget):
    if budget % (q+1):
        raise ValueError(f'Cannot match {budget} queries for q={q}')
    return budget // (q+1)


def targets(q, extended=False):
    updates, budget = limits(extended)
    return updates, query_step(q, budget)


def extend_schedule(qs):
    # Each target is absolute, including every training forward in the earlier runs.
    return [(q, query_step(q, budget)) for budget in EXTEND_BUDGETS for q in qs]


def schedule(qs, smoke=False, extended=False):
    # Finish the matched-step comparison first. q=16 reaches its query budget earlier.
    if smoke:
        return [(q, 1) for q in qs]
    plan = [(q, *targets(q, extended)) for q in qs]
    return ([(q, steps) for q, steps, _ in plan] +
            [(q, end) for q, steps, end in reversed(plan) if end > steps])


def config(meta, device, q, extended=False):
    updates, budget = limits(extended)
    return dict(study=STUDY, meta=meta, device=device, q=q, seed=SEED, rank=64,
                interval=100, lr=.01, sigma=.001, vector_lr=.0001, weight_decay=0.,
                head_init='zeros', batch_size=2 if meta['smoke'] and device == 'cpu' else 256,
                eval_batch=64, updates=updates, budget=budget, multiple_sample=True,
                augmentation='RandomResizedCrop(224,scale=(.05,1),ratio=(3/4,4/3))',
                sampling='round_robin_full_batches', optimizer_sha256=digest(OPTIMIZER))


def extension_config(meta, device, q):
    return dict(config(meta, device, q, extended=True),
                budget=EXTEND_BUDGETS[-1], query_budgets=list(EXTEND_BUDGETS))


def optimizer(model, cfg):
    # Load exactly the repository's ViT optimizer, including its fixed 1-D learning rate.
    spec = importlib.util.spec_from_file_location('vit_zo_optimizer', OPTIMIZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(zo_optimizer='muon', zo_eps=cfg['sigma'], learning_rate=cfg['lr'],
                           multiple_sample=True, num_samples=cfg['q'], n_gpu=1,
                           step_interval=cfg['interval'], rank_r=cfg['rank'],
                           weight_decay=cfg['weight_decay'])
    return module.LowDimOptimizer(model, args)


def gains(base, scale):
    # Use the same coordinates for probes AND updates as G2 full-model MeZO.
    result = {k: scale if is_residual(k) else 1. for k in base}
    for i, s in SCALES.items():
        if f'b{i}.fc1.weight' in base:
            result[f'b{i}.fc1.weight'] *= s
            result[f'b{i}.fc1.bias'] *= s
            result[f'b{i}.fc2.weight'] /= s
    return result


class Student(nn.Module):
    """The optimizer works on deltas in the coordinates before G2 rescaling."""
    def __init__(self, spec, base, cfg):
        super().__init__()
        self.spec, self.base = spec, base
        self.gains = gains(base, cfg['meta']['residual_scale'])
        self.delta = nn.ParameterList([nn.Parameter(torch.zeros_like(t)) for t in base.values()])
        self.queries = 0

    def weights(self):
        return {k: torch.add(w, change, alpha=self.gains[k])
                for (k, w), change in zip(self.base.items(), self.delta)}

    def forward(self, x, y):
        self.queries += 1
        logits, _ = classify(self.spec, StudentOps(self.weights()), x)
        return F.cross_entropy(logits, y)


@torch.no_grad()
def update(model, opt, seed, step, x, y):
    # Each q uses the same random seed for direction 0 and the same projection
    # refresh stream. The upstream perturbation resets torch's RNG per direction.
    if step != opt.step_curr+1:
        raise ValueError('Optimizer step mismatch')
    np.random.seed([seed, step])
    if step == 1 or step % opt.args.step_interval == 0:
        torch.manual_seed(1_000_000_000 + seed + step)
    loss = opt.zo_step(x, y).item()
    coefficients = opt.projected_grads_list
    q = opt.args.num_samples
    if model.queries != step*(q+1) or len(coefficients) != q:
        raise RuntimeError('Unexpected number of ZO-Muon training forward calls')
    if not math.isfinite(loss) or not all(map(math.isfinite, coefficients)):
        raise ArithmeticError(f'Nonfinite ZO loss or direction at step {step}')
    opt.zo_update()
    opt.saved_u.clear()
    return loss, max(map(abs, coefficients))


def restore(path, report, model, opt, seed):
    rows = report['runs'].setdefault(str(seed), [])
    cfg = report['config']
    if path.exists() and not cfg['meta']['smoke']:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['seed'] != seed or state['keys'] != list(model.base)
                or state['rows'][:len(rows)] != rows):
            raise ValueError('Incompatible ZO-Muon checkpoint')
        rows = report['runs'][str(seed)] = state['rows']
        model.load_state_dict(state['delta'])
        model.queries = rows[-1]['queries']
        opt.step_curr = rows[-1]['step']
        opt.P_matrices = {k: p.to(cfg['device']) for k, p in state['basis'].items()}
        expected = {name: (param.shape[0], min(param.shape[0], cfg['rank']))
                    for name, param in model.named_parameters() if param.ndim >= 2}
        shapes = {k: tuple(v.shape) for k, v in opt.P_matrices.items()}
        if model.queries != opt.step_curr*(cfg['q']+1) or (opt.step_curr and shapes != expected):
            raise ValueError('Incompatible query count or incomplete projection state')
    elif rows:
        raise FileNotFoundError(path)
    return rows


def import_previous(source, cfg, model, opt, seed):
    """Reuse completed weights, projections and history without writing to the source."""
    path = source/'report.json'
    checkpoint = source/f'{seed}.pt'
    from_run = 'query_budgets' in cfg
    if not from_run and not path.exists() and not checkpoint.exists():
        emit('no_pilot', q=cfg['q'], start_step=0, path=str(source))
        return []
    if not path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f'Expected {path} and {checkpoint} to resume q={cfg["q"]}')
    previous = json.loads(path.read_text())
    updates, budget = limits(from_run)
    expected = dict(cfg, updates=updates, budget=budget)
    expected.pop('query_budgets', None)
    status = 'completed' if from_run else 'pilot_only'
    steps = targets(cfg['q'], from_run)
    rows = previous['runs'].get(str(seed), [])
    if (previous['config'] != expected or previous['status'] != status or previous['seeds'] != [seed]
            or previous['target'] != max(steps) or not rows or rows[-1]['step'] != max(steps)
            or not {0, *steps}.issubset(r['step'] for r in rows)
            or any(r['queries'] != r['step']*(cfg['q']+1)
                   or r['train_samples'] != r['step']*cfg['batch_size'] for r in rows)):
        raise ValueError(f'Incompatible or incomplete ZO-Muon source at {path}')
    restored = restore(checkpoint, previous, model, opt, seed)
    if restored != rows:
        raise ValueError(f'Checkpoint and report disagree at {source}')
    return restored


@torch.no_grad()
def train_seed(root, report, spec, base, data, seed, *, previous_root=None):
    cfg, target = report['config'], report['target']
    bs, device, q = cfg['batch_size'], cfg['device'], cfg['q']
    model = Student(spec, base, cfg)
    opt = optimizer(model, cfg)
    path = root/f'{seed}.pt'
    rows = restore(path, report, model, opt, seed)
    batches = TrainBatches(data, seed, bs)

    def checkpoint():
        if not cfg['meta']['smoke']:
            save(path, dict(config=cfg, seed=seed, rows=rows, keys=list(base),
                            delta=model.state_dict(), basis=opt.P_matrices))
        report.pop('progress', None)
        write_json(root/'report.json', report)

    if not rows and previous_root is not None:
        source = previous_root/f'q{q}'
        rows.extend(import_previous(source, cfg, model, opt, seed))
        if rows:
            stage = 'run' if 'query_budgets' in cfg else 'pilot'
            report[f'{stage}_step'] = opt.step_curr
            checkpoint()
            emit(f'{stage}_restored', q=q, step=opt.step_curr, queries=model.queries, path=str(source))

    def record(step):
        params = model.weights()
        ops = StudentOps(params, audit=True)
        score = validate(spec, ops, data['val'], cfg)
        if device == 'cuda':
            report['peak_allocated_mib'] = max(report.get('peak_allocated_mib', 0),
                                               round(torch.cuda.max_memory_allocated()/2**20, 1))
        failures = ops.report()['failures']
        row = dict(step=step, queries=model.queries, image_forwards=model.queries*bs,
                   train_samples=step*bs, delta_l2=delta_norms(params, base), failures=failures,
                   new_failures=sorted(set(failures)-set(rows[0]['failures'])) if rows else [], **score)
        rows.append(row)
        checkpoint()
        emit('step_evaluation', q=q, seed=seed, **row)

    if not rows:
        record(0)
    elapsed = 0.
    start = rows[-1]['step']
    milestones = {query_step(q, b) for b in cfg.get('query_budgets', [cfg['budget']])}
    milestones.update((cfg['updates'], target))
    for step in range(start+1, target+1):
        t = time.monotonic()
        owner, pixels, labels = batches[step-1]
        x = pixels.to(device).permute(0, 3, 1, 2).contiguous().float().div_(255.).sub_(.5).div_(.5)
        loss, peak = update(model, opt, seed, step, x, labels.to(device))
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed += time.monotonic()-t
        if step == start+1 or step % 10 == 0 or step == target:
            progress = dict(step=step, target=target, owner=owner, queries=model.queries,
                            train_samples=bs*step, loss=loss, max_abs_c=peak,
                            seconds_per_step=round(elapsed/(step-start), 4))
            report['progress'] = progress
            write_json(root/'report.json', report)
            emit('training_progress', q=q, **progress)
        if step in milestones or step % 100 == 0:
            record(step)


def summary(root, qs, stage='pilot'):
    continuation = stage == 'extend'
    updates, budget = limits(stage in ('run', 'extend'))
    if continuation:
        # Include the matched 15,300-query scores, even though q=16 ran on to 17,000.
        comparisons = (budget, *EXTEND_BUDGETS)
        budget = EXTEND_BUDGETS[-1]
    else:
        comparisons = (None, budget)
    print(f'G2 ViT-B/16 | CIFAR-100 | 全参数 ZO-Muon | 种子 {SEED} | {root}')
    scores = {}
    common = None
    for q in qs:
        path = root/f'q{q}'/'report.json'
        if not path.exists():
            print(f'q={q} 待运行')
            continue
        report = json.loads(path.read_text())
        cfg = report['config']
        shared = {k: v for k, v in cfg.items() if k != 'q'}
        if (cfg['study'] != STUDY or cfg['q'] != q or cfg['seed'] != SEED or
                (cfg['updates'], cfg['budget']) != (updates, budget) or
                (continuation and cfg.get('query_budgets') != list(EXTEND_BUDGETS)) or
                (common is not None and common != shared)):
            raise ValueError(f'Incompatible ZO-Muon report {path}')
        common = shared
        rows = report['runs'].get(str(SEED), [])
        scores[q] = {row['step']: row for row in rows}
        last = rows[-1]['step'] if rows else 0
        now = report.get('progress', {}).get('step', last)
        limit = 1 if cfg['meta']['smoke'] else max(updates, query_step(q, budget))
        state = report['status']
        if state == 'pilot_only' and continuation:
            state = f'{EXTEND_BUDGETS[0]} 次前向完成，等待续跑'
        elif state == 'pilot_only':
            state = '预实验完成' if last == limit else '等步数完成，等待续跑'
        print(f"q={q:2d} | {state} | 进度 {now}/{limit} | 已验证至 {last} "
              f"| 峰值显存 {report.get('peak_allocated_mib', '-')} MiB")
        if 'error' in report:
            print(report['error'])
        if rows:
            print(f"  初始 Top-1 {rows[0]['top1']:.2%} | 初始越界 {rows[0]['failures']}")
            if stage in ('run', 'extend'):
                origin = (f"沿用第二阶段 {report.get('run_step', 0)} 步" if continuation
                          else f"沿用预实验 {report.get('pilot_step', 0)} 步")
                print(f"  {origin} | 最近验证 Top-1 {rows[-1]['top1']:.2%} "
                      f"| CE {rows[-1]['loss']:.6f} | 累计训练批前向 {rows[-1]['queries']}")
    if not common or common['meta']['smoke']:
        return
    print(f"BS={common['batch_size']} | 矩阵 lr={common['lr']} | 向量 lr={common['vector_lr']} "
          f"| rank={common['rank']} | σ={common['sigma']} | 只计训练批前向")
    for queries in comparisons:
        print(f'等更新步数 {updates}' if queries is None else f'等查询预算 {queries}')
        top1 = {}
        for q in qs:
            step = updates if queries is None else query_step(q, queries)
            row = scores.get(q, {}).get(step)
            if row is None:
                print(f'q={q:2d} | 第 {step} 步待验证')
                continue
            if (row['queries'] != step*(q+1) or row['samples'] != 5000
                    or row['train_samples'] != step*common['batch_size']):
                raise ValueError('Unexpected training budget or validation split')
            top1[q] = row['top1']
            print(f"q={q:2d} | {step:3d} 步 | {row['queries']:4d} 次 | 样本 {row['train_samples']} "
                  f"| Top-1 {row['top1']:.2%} | CE {row['loss']:.6f} | 新增越界 {row['new_failures']}")
        if continuation and 8 in top1 and 16 in top1:
            print(f"  q=16 较 q=8 的 Top-1 差值 {(top1[16]-top1[8])*100:+.2f} pp")


def run(a):
    stage = 'pilot' if a.stage == 'status' else a.stage.removesuffix('-status')
    root = a.output/stage
    if a.stage.endswith('status'):
        return summary(root, a.q, stage)
    smoke = stage == 'smoke'
    if a.device == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to a single GPU per ZO-Muon process')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    spec, params, data, meta = prepare(a, smoke, dataset='cifar100')
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if (spec['classes'] != 100 or sizes != [13334, 13333, 13333] or
            len(data['val']) != (100 if smoke else 5000) or
            any(torch.count_nonzero(params['head.'+k]) for k in ('weight', 'bias'))):
        raise ValueError('Expected the zero-head CIFAR-100 G2 transfer setup')
    base = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    del params
    failed = []
    previous = {'run': 'pilot', 'extend': 'run'}.get(stage)
    trainer = partial(train_seed, previous_root=a.output/previous) if previous else train_seed
    jobs = extend_schedule(a.q) if stage == 'extend' else schedule(a.q, smoke, stage == 'run')
    for q, target in jobs:
        if q in failed:
            continue
        cfg = (extension_config(meta, a.device, q) if stage == 'extend'
               else config(meta, a.device, q, stage == 'run'))
        if a.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        emit('start', q=q, target=target, bs=cfg['batch_size'], seed=SEED, path=str(root/f'q{q}'))
        status = 'smoke_only' if smoke else 'pilot_only'
        if previous and target == max(cfg['updates'], query_step(q, cfg['budget'])):
            status = 'completed'
        try:
            run_experiment(root/f'q{q}', spec, base, data, cfg, target, [SEED], status, trainer=trainer)
        except ArithmeticError as exc:
            failed.append(q)
            emit('numerical_failure', q=q, error=str(exc))
    summary(root, a.q, stage)
    if failed:
        raise SystemExit(f'Numerical failure for q={failed}. See the individual reports.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['smoke', 'pilot', 'status', 'run', 'run-status',
                                     'extend', 'extend-status'])
    p.add_argument('q', type=int, nargs='*')
    for key in ('archive', 'splits', 'student', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    choices = {'run': RUN_QS, 'extend': EXTEND_QS}.get(args.stage.removesuffix('-status'), QS)
    args.q = args.q or list(choices)
    if len(set(args.q)) != len(args.q) or not set(args.q) <= set(choices):
        p.error(f'Choose distinct q values from {choices}')
    run(args)
