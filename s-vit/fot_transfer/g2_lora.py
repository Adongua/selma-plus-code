"""First-order Adam or two-query MeZO for Q/V LoRA and a random G2 classifier."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps, classify
from .calibrate import emit
from .full_zo import Directions
from .g2_cifar import metrics, prepare
from .g2_fozo import SEEDS, initialize
from .grid_fot import training_stream

PILOT = 1200
MEZO_FORMAT = 'g2_mezo_lora_v1'


def initialize_trainable(spec, cfg, seed):
    device = cfg['device']
    head = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), seed, device)['fozo_head']
    trainable = {'head.'+k: nn.Parameter(v) for k, v in head.items()}
    generator = torch.Generator().manual_seed(seed + 200)
    dim, rank = spec['dim'], cfg['rank']
    for i in range(len(spec['blocks'])):
        for part in ('q', 'v'):
            name = f'b{i}.{part}'
            a = torch.empty(rank, dim).uniform_(-dim**-.5, dim**-.5, generator=generator)
            trainable[name+'.A'] = nn.Parameter(a.to(device))
            trainable[name+'.B'] = nn.Parameter(torch.zeros(dim, rank, device=device))
    return trainable


class LoRAOps(StudentOps):
    def __init__(self, base, trainable, cfg, audit=False):
        super().__init__({**base, **trainable}, audit=audit)
        self.scale = cfg['alpha']/cfg['rank']

    def check(self, x, bound, site):
        # Only collect validation ranges. Training uses CE without distillation penalties.
        if self.audit:
            super().check(x, bound, site)

    def linear(self, x, name):
        out = super().linear(x, name)
        if not name.endswith('.qkv'):
            return out
        block = name.removesuffix('.qkv')

        def residual(part):
            key = block+'.'+part
            low = F.linear(x, self.params[key+'.A'])
            return self.scale*F.linear(low, self.params[key+'.B'])

        q, k, v = out.chunk(3, dim=-1)
        return torch.cat((q+residual('q'), k, v+residual('v')), dim=-1)


def adam(trainable, cfg):
    head = [v for k, v in trainable.items() if k.startswith('head.')]
    adapters = [v for k, v in trainable.items() if not k.startswith('head.')]
    return torch.optim.Adam([dict(params=adapters, lr=cfg['lr']),
                             dict(params=head, lr=cfg['head_lr'])])


@torch.no_grad()
def mezo_step(spec, base, trainable, cfg, sampler, step, x, y):
    """Probe one joint direction. Keep the center intact until both losses are finite."""
    sigma = cfg['sigma']
    z = sampler.sample(trainable, step)

    def probe(offset):
        shifted = {k: torch.add(v, z[k], alpha=offset) for k, v in trainable.items()}
        logits, _ = classify(spec, LoRAOps(base, shifted, cfg), x)
        return F.cross_entropy(logits, y)

    plus, minus = torch.stack((probe(sigma), probe(-sigma))).tolist()
    coefficient = (plus-minus)/(2*sigma)
    if not math.isfinite(coefficient):
        raise ArithmeticError(f'nonfinite MeZO-LoRA coefficient at step {step}')
    updated = {}
    for k, v in trainable.items():
        lr = cfg['head_lr'] if k.startswith('head.') else cfg['lr']
        updated[k] = torch.add(v, z[k], alpha=-lr*coefficient)
    if not torch.isfinite(torch.stack([v.abs().amax() for v in updated.values()])).all():
        raise ArithmeticError(f'nonfinite MeZO-LoRA update at step {step}')
    trainable.update(updated)
    return dict(queries=2*step, plus=plus, minus=minus, coefficient=coefficient)


@torch.no_grad()
def evaluate(spec, base, trainable, val, cfg):
    ops = LoRAOps(base, trainable, cfg, audit=True)
    # Match MeZO's validation precision for the final classification.
    features, labels = [], []
    for x, y in val.chunks(cfg['eval_batch']):
        _, cls = classify(spec, ops, x.to(cfg['device']))
        features.append(cls.contiguous().cpu().double())
        labels.append(y)
    score = metrics(trainable, (torch.cat(features), torch.cat(labels)))
    if not math.isfinite(score['loss']):
        raise ArithmeticError('nonfinite validation loss')
    b_norm = torch.linalg.vector_norm(torch.stack(
        [v.norm() for k, v in trainable.items() if k.endswith('.B')])).item()
    if not math.isfinite(b_norm):
        raise ArithmeticError('nonfinite LoRA parameters')
    return dict(**score, b_norm=b_norm, failures=ops.report()['failures'])


def log_progress(root, report, **progress):
    if report['config']['device'] == 'cuda':
        for key, value in [('peak_allocated_mib', torch.cuda.max_memory_allocated()),
                           ('peak_reserved_mib', torch.cuda.max_memory_reserved())]:
            report[key] = max(report.get(key, 0), round(value/2**20, 2))
    if progress:
        report['progress'] = progress
        emit('training_progress', **progress)
    else:
        report.pop('progress', None)
    write_json(root/'report.json', report)


def train_seed(root, report, spec, base, data, seed):
    cfg, target = report['config'], report['target']
    trainable = initialize_trainable(spec, cfg, seed)
    report['trainable_parameters'] = sum(v.numel() for v in trainable.values())
    mezo = cfg.get('format') == MEZO_FORMAT
    if mezo:
        trainable = {k: v.detach() for k, v in trainable.items()}
        initial_head = {k: v.clone() for k, v in trainable.items() if k.startswith('head.')}
        sampler = Directions('mezo', seed, 1, 1)
    else:
        optimizer = adam(trainable, cfg)
    checkpoint = root/f'{seed}.pt'
    rows = report['runs'].setdefault(str(seed), [])
    if checkpoint.exists() and not cfg['meta']['smoke']:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['seed'] != seed or state['rows'][:len(rows)] != rows
                or state['trainable'].keys() != trainable.keys()):
            raise ValueError('Incompatible LoRA checkpoint')
        rows = report['runs'][str(seed)] = state['rows']
        with torch.no_grad():
            for key, value in trainable.items():
                value.copy_(state['trainable'][key])
        if not mezo:
            optimizer.load_state_dict(state['adam'])
    elif rows:
        raise FileNotFoundError(checkpoint)
    if not mezo:
        ops = LoRAOps(base, trainable, cfg)
    completed = rows[-1]['step'] if rows else 0
    samples = rows[-1]['train_samples'] if rows else 0
    stream = training_stream(data, SimpleNamespace(batch_size=cfg['batch_size']), seed, completed)
    for step in range(completed+1 if rows else 0, target+1):
        if step:
            epoch, owner, x, y = next(stream)
            x, y = x.to(cfg['device']), y.to(cfg['device'])
            if mezo:
                stats = mezo_step(spec, base, trainable, cfg, sampler, step, x, y)
            else:
                optimizer.zero_grad(set_to_none=True)
                logits = classify(spec, ops, x)[0]
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise ArithmeticError(f'nonfinite training CE at seed {seed}, step {step}')
                loss.backward()
                optimizer.step()
            samples += len(y)
            if step == 1 or step % 100 == 0:
                if not mezo:
                    stats = dict(batch_ce=loss.item())
                log_progress(root, report, seed=seed, epoch=epoch, step=step,
                             train_samples=samples, owner=owner, **stats)
            if step not in (400, PILOT, 4800, target) and step % cfg['steps_per_epoch']:
                continue
        score = evaluate(spec, base, trainable, data['val'], cfg)
        if step and score['b_norm'] == 0:
            raise ArithmeticError('No LoRA B update detected')
        gain = 100*(score['top1']-rows[0]['top1']) if rows else 0.
        row = dict(step=step, train_samples=samples, gain_pp=gain, **score)
        if mezo:
            head_delta = torch.linalg.vector_norm(torch.stack(
                [(trainable[k]-v).norm() for k, v in initial_head.items()])).item()
            if step and head_delta == 0:
                raise ArithmeticError('No MeZO classifier update detected')
            row.update(queries=2*step, head_delta_l2=head_delta)
        snapshot = dict(config=cfg, seed=seed, rows=rows+[row],
                        trainable={k: v.detach() for k, v in trainable.items()})
        if not mezo:
            snapshot['adam'] = optimizer.state_dict()
        save(checkpoint, snapshot)
        rows.append(row)
        log_progress(root, report)
        emit('step_evaluation', seed=seed, **row)


def summary(report):
    cfg = report['config']
    mezo = cfg.get('format') == MEZO_FORMAT
    method = 'MeZO-LoRA' if mezo else 'LoRA'
    sigma = f" | sigma={cfg['sigma']:g}" if mezo else ''
    print(f"CIFAR-10 {method} | {report['status']} | BS={cfg['batch_size']} | r={cfg['rank']} "
          f"| alpha={cfg['alpha']} | lr={cfg['lr']:g} | head_lr={cfg['head_lr']:g}{sigma} "
          f"| 目标 {report['target']} 步 | 可训练参数 {report.get('trainable_parameters', '初始化中')}")
    if 'peak_allocated_mib' in report:
        print(f"PyTorch 峰值显存 allocated {report['peak_allocated_mib']} MiB "
              f"| reserved {report['peak_reserved_mib']} MiB")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    by_step = {}
    for seed, rows in sorted(report['runs'].items()):
        if rows:
            last = rows[-1]
            delta = f" | 分类头 ΔL2 {last['head_delta_l2']:.6f}" if mezo else ''
            print(f"{seed} | 已保存 {last['step']} 步 | {rows[0]['top1']:.2%} → {last['top1']:.2%} "
                  f"| CE {last['loss']:.6f} | B L2 {last['b_norm']:.6f}{delta} | 验证越界 {last['failures']}")
        for row in rows:
            by_step.setdefault(row['step'], []).append(row)
    for step, rows in sorted(by_step.items()):
        acc = [r['top1'] for r in rows]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        queries = f" | 训练查询 {rows[0]['queries']}" if mezo else ''
        print(f"{step:5d} 步 | n={len(rows)} | 每种子样本 {rows[0]['train_samples']}{queries} "
              f"| Top-1 {statistics.mean(acc):.2%}{spread} "
              f"| CE {statistics.mean(r['loss'] for r in rows):.6f} "
              f"| 较初始 {statistics.mean(r['gain_pp'] for r in rows):+.3f} pp")


def run(a):
    mezo = a.stage.startswith('mezo-lora')
    method = 'mezo-lora' if mezo else 'lora'
    smoke = a.stage.endswith('-smoke')
    root = a.output/(method + ('-smoke-v1' if smoke else '-v1'))
    path = root/'report.json'
    if a.stage.endswith('-status'):
        if path.exists():
            summary(json.loads(path.read_text()))
        else:
            print(f'未找到正式报告 {path}')
        return
    torch.set_float32_matmul_precision('highest')
    spec, params, data, meta = prepare(a, smoke)
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if not smoke and sizes + [len(data['val'])] != [13334, 13333, 13333, 5000]:
        raise ValueError('Unexpected train/validation split')
    cfg = dict(format='g2_lora_v1', meta=meta, device=a.device, batch_size=4,
               lr=a.lr, head_lr=a.head_lr, rank=a.rank, alpha=a.alpha, eval_batch=a.eval_batch,
               steps_per_epoch=sum(math.ceil(n/4) for n in sizes))
    if mezo:
        cfg.update(format=MEZO_FORMAT, sigma=a.sigma)
    target = 2 if smoke else PILOT if a.pilot else 5*cfg['steps_per_epoch']
    seeds = SEEDS[:1] if smoke or a.pilot else SEEDS
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A smoke test must actually measure this device, even after an earlier run.
        report = dict(config=cfg, runs={})
        if not smoke and path.exists():
            report = json.loads(path.read_text())
            if report['config'] != cfg:
                raise ValueError('Incompatible LoRA run. Use a separate G2_CIFAR_OUT.')
            if report['target'] > target or (report['target'] == target and
                                             report['status'] in ('completed', 'pilot_only')):
                summary(report)
                return
        if a.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        base = {k: v.detach().to(device=a.device, dtype=torch.float32) for k, v in params.items()}
        report.update(status='running', target=target, seeds=list(seeds))
        report.pop('error', None)
        log_progress(root, report)
        try:
            for seed in seeds:
                train_seed(root, report, spec, base, data, seed)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          error=repr(exc))
            write_json(path, report)
            raise
        report['status'] = 'smoke_only' if smoke else 'pilot_only' if a.pilot else 'completed'
        log_progress(root, report)
        summary(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[name+suffix for name in ('lora', 'mezo-lora')
                                          for suffix in ('', '-smoke', '-status')])
    for key in ('student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--alpha', type=float, default=4.)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--head-lr', type=float,
                        help='defaults to --lr for MeZO-LoRA and 1e-3 for first-order LoRA')
    parser.add_argument('--sigma', type=float, help='MeZO-LoRA perturbation scale (default 1e-3)')
    args = parser.parse_args()
    mezo = args.stage.startswith('mezo-lora')
    if args.head_lr is None:
        args.head_lr = args.lr if mezo else 1e-3
    if mezo:
        if args.sigma is None:
            args.sigma = 1e-3
        if not 0 < args.sigma < math.inf:
            parser.error('sigma must be positive and finite')
    elif args.sigma is not None:
        parser.error('--sigma only applies to mezo-lora')
    if min(args.eval_batch, args.rank) < 1 or not all(
            0 < v < math.inf for v in (args.lr, args.head_lr, args.alpha)):
        parser.error('batch size, rank, learning rates and alpha must be positive and finite')
    run(args)
