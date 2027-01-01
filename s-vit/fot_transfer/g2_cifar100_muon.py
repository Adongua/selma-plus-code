"""Single-GPU CIFAR-100 pilot of full-parameter ZO-Muon on the G2 student."""
import argparse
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
OPTIMIZER = VIT_ROOT/'zo_optimizer.py'


def targets(q):
    return UPDATES, BUDGET // (q+1)


def schedule(qs, smoke=False):
    # Finish the matched-step comparison first. q=16 reaches its query budget
    # before the 100th update, so it needs no second pass.
    if smoke:
        return [(q, 1) for q in qs]
    return ([(q, UPDATES) for q in qs] +
            [(q, targets(q)[1]) for q in reversed(qs) if targets(q)[1] > UPDATES])


def config(meta, device, q):
    return dict(study=STUDY, meta=meta, device=device, q=q, seed=SEED, rank=64,
                interval=100, lr=.01, sigma=.001, vector_lr=.0001, weight_decay=0.,
                head_init='zeros', batch_size=2 if meta['smoke'] and device == 'cpu' else 256,
                eval_batch=64, updates=UPDATES, budget=BUDGET, multiple_sample=True,
                augmentation='RandomResizedCrop(224,scale=(.05,1),ratio=(3/4,4/3))',
                sampling='round_robin_full_batches', optimizer_sha256=digest(OPTIMIZER))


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
        expected = {name for name, param in model.named_parameters() if param.ndim >= 2}
        if model.queries != opt.step_curr*(cfg['q']+1) or (opt.step_curr and set(opt.P_matrices) != expected):
            raise ValueError('Incompatible query count or incomplete projection state')
    elif rows:
        raise FileNotFoundError(path)
    return rows


@torch.no_grad()
def train_seed(root, report, spec, base, data, seed):
    cfg, target = report['config'], report['target']
    bs, device, q = cfg['batch_size'], cfg['device'], cfg['q']
    model = Student(spec, base, cfg)
    opt = optimizer(model, cfg)
    path = root/f'{seed}.pt'
    rows = restore(path, report, model, opt, seed)
    batches = TrainBatches(data, seed, bs)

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
        if not cfg['meta']['smoke']:
            save(path, dict(config=cfg, seed=seed, rows=rows, keys=list(base),
                            delta=model.state_dict(), basis=opt.P_matrices))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('step_evaluation', q=q, seed=seed, **row)

    if not rows:
        record(0)
    elapsed = 0.
    start = rows[-1]['step']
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
        if step in targets(q) or step == target or step % 100 == 0:
            record(step)


def summary(root, qs):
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
                (cfg['updates'], cfg['budget']) != (UPDATES, BUDGET) or
                (common is not None and common != shared)):
            raise ValueError(f'Incompatible ZO-Muon report {path}')
        common = shared
        rows = report['runs'].get(str(SEED), [])
        scores[q] = {row['step']: row for row in rows}
        last = rows[-1]['step'] if rows else 0
        now = report.get('progress', {}).get('step', last)
        limit = 1 if cfg['meta']['smoke'] else max(targets(q))
        state = report['status']
        if state == 'pilot_only':
            state = '预实验完成' if last == limit else '等步数完成，等待续跑'
        print(f"q={q:2d} | {state} | 进度 {now}/{limit} | 已验证至 {last} "
              f"| 峰值显存 {report.get('peak_allocated_mib', '-')} MiB")
        if 'error' in report:
            print(report['error'])
        if rows:
            print(f"  初始 Top-1 {rows[0]['top1']:.2%} | 初始越界 {rows[0]['failures']}")
    if not common or common['meta']['smoke']:
        return
    print(f"BS={common['batch_size']} | 矩阵 lr={common['lr']} | 向量 lr={common['vector_lr']} "
          f"| rank={common['rank']} | σ={common['sigma']} | 只计训练批前向")
    for i, label in enumerate((f'等更新步数 {UPDATES}', f'等查询预算 {BUDGET}')):
        print(label)
        for q in qs:
            step = targets(q)[i]
            row = scores.get(q, {}).get(step)
            if row is None:
                print(f'q={q:2d} | 第 {step} 步待验证')
                continue
            if (row['queries'] != step*(q+1) or row['samples'] != 5000
                    or row['train_samples'] != step*common['batch_size']):
                raise ValueError('Unexpected training budget or validation split')
            print(f"q={q:2d} | {step:3d} 步 | {row['queries']:4d} 次 | 样本 {row['train_samples']} "
                  f"| Top-1 {row['top1']:.2%} | CE {row['loss']:.6f} | 新增越界 {row['new_failures']}")


def run(a):
    smoke = a.stage == 'smoke'
    root = a.output/('smoke' if smoke else 'pilot')
    if a.stage == 'status':
        return summary(root, a.q)
    if a.device == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to a single GPU for this serial pilot')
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
    for q, target in schedule(a.q, smoke):
        if q in failed:
            continue
        cfg = config(meta, a.device, q)
        if a.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        emit('start', q=q, target=target, bs=cfg['batch_size'], seed=SEED, path=str(root/f'q{q}'))
        try:
            run_experiment(root/f'q{q}', spec, base, data, cfg, target, [SEED],
                           'smoke_only' if smoke else 'pilot_only', trainer=train_seed)
        except ArithmeticError as exc:
            failed.append(q)
            emit('numerical_failure', q=q, error=str(exc))
    summary(root, a.q)
    if failed:
        raise SystemExit(f'Numerical failure for q={failed}. See the individual reports.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['smoke', 'pilot', 'status'])
    p.add_argument('q', type=int, nargs='*')
    for key in ('archive', 'splits', 'student', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    args.q = args.q or list(QS)
    if len(set(args.q)) != len(args.q) or not set(args.q) <= set(QS):
        p.error('Choose distinct q values from 1, 4, 8, 16')
    run(args)
