"""CIFAR and Tiny-ImageNet SFT, Q/V LoRA and shallow prompts on ViT-B/16 and ViTLite."""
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
from .g2_cifar import metrics, prepare, transfer_steps
from .g2_fozo import SEEDS, encode, initialize
from .g2_mezo import coefficient_stats, evaluation_due
from .grid_fot import training_stream
from .vit21k_original import OriginalOps

MEZO_FORMAT = 'g2_mezo_lora_v1'
MEZO_PT_FORMAT = 'g2_mezo_pt_v1'
MEZO_SFT_FORMAT = 'g2_mezo_sft_v1'
SFT_FORMAT = 'g2_sft_adamw_v1'
PT_FORMAT = 'g2_pt_adamw_v1'
FORMATS = {'lora': 'g2_lora_v1', 'mezo-lora': MEZO_FORMAT,
           'lora-adamw': 'g2_lora_adamw_v1', 'sft': SFT_FORMAT, 'pt': PT_FORMAT,
           'mezo-pt': MEZO_PT_FORMAT}
ORIGINAL_FORMATS = {name: FORMATS[name].replace('g2_', 'original_') for name in ('sft', 'pt', 'lora-adamw')}
VITLITE_FORMATS = {'zo-sft': 'vitlite_mezo_sft_v1', 'zo-pt': 'vitlite_mezo_pt_v1',
                   'zo-lora': 'vitlite_mezo_lora_v1'}
SFT = (SFT_FORMAT, ORIGINAL_FORMATS['sft'], MEZO_SFT_FORMAT, VITLITE_FORMATS['zo-sft'])
PROMPTS = (PT_FORMAT, MEZO_PT_FORMAT, ORIGINAL_FORMATS['pt'], VITLITE_FORMATS['zo-pt'])
ZERO_ORDER = (MEZO_FORMAT, MEZO_PT_FORMAT, MEZO_SFT_FORMAT, *VITLITE_FORMATS.values())


def initialize_trainable(spec, cfg, seed, base=None):
    device = cfg['device']
    init = dict(head_std=cfg.get('head_std', .001), tokens=3, prompt_std=cfg.get('prompt_std', 0.))
    states = initialize(spec, init, seed, device)
    head = states['fozo_head']
    trainable = {'head.'+k: nn.Parameter(v) for k, v in head.items()}
    if cfg.get('format') in SFT:
        # Keep the pretrained tensors immutable across seeds and restarts.
        trainable.update({k: nn.Parameter(v.detach().clone()) for k, v in base.items()
                          if not k.startswith('head.')})
        return trainable
    if cfg.get('format') in PROMPTS:
        trainable['prompt'] = nn.Parameter(states['fozo_joint']['prompt'])
        return trainable
    generator = torch.Generator().manual_seed(seed + 200)
    dim, rank = spec['dim'], cfg['rank']
    for i in range(len(spec['blocks'])):
        for part in ('q', 'v'):
            name = f'b{i}.{part}'
            a = torch.empty(rank, dim).uniform_(-dim**-.5, dim**-.5, generator=generator)
            trainable[name+'.A'] = nn.Parameter(a.to(device))
            trainable[name+'.B'] = nn.Parameter(torch.zeros(dim, rank, device=device))
    return trainable


class TransferOps(StudentOps):
    def check(self, x, bound, site):
        # Only collect validation ranges. Training uses CE without distillation penalties.
        if self.audit:
            super().check(x, bound, site)


class QVLoRA:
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


class LoRAOps(QVLoRA, TransferOps):
    def __init__(self, base, trainable, cfg, audit=False):
        super().__init__({**base, **trainable}, audit=audit)
        self.scale = cfg['alpha']/cfg['rank']


class OriginalLoRAOps(QVLoRA, OriginalOps):
    def __init__(self, params, cfg):
        super().__init__(params)
        self.scale = cfg['alpha']/cfg['rank']


def make_ops(base, trainable, cfg, audit=False):
    if cfg.get('format') in ORIGINAL_FORMATS.values():
        if cfg['format'] == ORIGINAL_FORMATS['lora-adamw']:
            return OriginalLoRAOps({**base, **trainable}, cfg)
        return OriginalOps({**base, **trainable}, prompt_tokens=cfg.get('tokens', 0))
    if cfg.get('format') in PROMPTS or cfg.get('format') in SFT:
        return TransferOps({**base, **trainable}, audit=audit, prompt_tokens=cfg.get('tokens', 0))
    return LoRAOps(base, trainable, cfg, audit)


def predict(spec, ops, x, cfg):
    if not ops.prompt_tokens:
        return classify(spec, ops, x)
    # Optimize the same unscaled prompt coordinates in PT and MeZO-PT.
    prompt = ops.params['prompt']
    if cfg['format'] in (PT_FORMAT, MEZO_PT_FORMAT):
        prompt = prompt * cfg['meta']['residual_scale']
    features = encode(spec, ops, x, prompt)
    logits = ops.linear(features, 'head')
    ops.check(logits, 64, 'logits')
    return logits, features


def adam(trainable, cfg):
    head = [v for k, v in trainable.items() if k.startswith('head.')]
    other = [v for k, v in trainable.items() if not k.startswith('head.')]
    groups = [dict(params=other, lr=cfg['lr']), dict(params=head, lr=cfg['head_lr'])]
    if 'weight_decay' in cfg:
        return torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    return torch.optim.Adam(groups)


@torch.no_grad()
def mezo_step(spec, base, trainable, cfg, sampler, step, x, y):
    """Probe one joint direction. Keep the center intact until both losses are finite."""
    sigma = cfg['sigma']
    z = sampler.sample(trainable, step)

    def probe(offset):
        shifted = {k: torch.add(v, z[k], alpha=offset) for k, v in trainable.items()}
        logits, _ = predict(spec, make_ops(base, shifted, cfg), x, cfg)
        return F.cross_entropy(logits, y)

    plus, minus = torch.stack((probe(sigma), probe(-sigma))).tolist()
    coefficient = (plus-minus)/(2*sigma)
    if not math.isfinite(coefficient):
        raise ArithmeticError(f'nonfinite MeZO coefficient at step {step}')
    updated = {}
    for k, v in trainable.items():
        lr = cfg['head_lr'] if k.startswith('head.') else cfg['lr']
        updated[k] = torch.add(v, z[k], alpha=-lr*coefficient)
    if not torch.isfinite(torch.stack([v.abs().amax() for v in updated.values()])).all():
        raise ArithmeticError(f'nonfinite MeZO update at step {step}')
    trainable.update(updated)
    return dict(queries=2*step, plus=plus, minus=minus, coefficient=coefficient)


@torch.no_grad()
def evaluate(spec, base, trainable, val, cfg):
    ops = make_ops(base, trainable, cfg, audit=True)
    # Match MeZO's validation precision for the final classification.
    features, labels = [], []
    for x, y in val.chunks(cfg['eval_batch']):
        _, cls = predict(spec, ops, x.to(cfg['device']), cfg)
        features.append(cls.contiguous().cpu().double())
        labels.append(y)
    score = metrics(trainable, (torch.cat(features), torch.cat(labels)))
    if not math.isfinite(score['loss']):
        raise ArithmeticError('nonfinite validation loss')
    audit = None if isinstance(ops, OriginalOps) else ops.report()
    score['failures'] = None if audit is None else audit['failures']
    if cfg.get('format') in VITLITE_FORMATS.values():
        score['out_of_range'] = {key: audit['sites'][key] for key in audit['failures']}
    if cfg.get('format') in PROMPTS or cfg.get('format') in SFT:
        return score
    b_norm = torch.linalg.vector_norm(torch.stack(
        [v.norm() for k, v in trainable.items() if k.endswith('.B')])).item()
    if not math.isfinite(b_norm):
        raise ArithmeticError('nonfinite LoRA parameters')
    return dict(**score, b_norm=b_norm)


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


def record_stability(row, rows, coefficients, trainable, initial_lora):
    # Compare with step zero even if a site disappears and later returns.
    baseline = rows[0] if rows else row
    row['new_failures'] = sorted(set(row['failures']) - set(baseline['failures']))
    if initial_lora:
        # B starts at zero, but changes to A also contribute to adapter displacement.
        row['lora_delta_l2'] = torch.linalg.vector_norm(torch.stack([
            (trainable[k] - v).norm() for k, v in initial_lora.items()])).item()
    if coefficients:
        stats = coefficient_stats(coefficients)
        peak = max(range(len(coefficients)), key=lambda i: abs(coefficients[i]))
        stats['max_abs_step'] = row['step'] - len(coefficients) + 1 + peak
        row['coefficient'] = stats


def train_seed(root, report, spec, base, data, seed, *, stream_factory=None):
    cfg, target = report['config'], report['target']
    trainable = initialize_trainable(spec, cfg, seed, base)
    report['trainable_parameters'] = sum(v.numel() for v in trainable.values())
    mezo = cfg.get('format') in ZERO_ORDER
    optimizer_key = 'adamw' if 'weight_decay' in cfg else 'adam'
    initial_head = {k: v.detach().clone() for k, v in trainable.items() if k.startswith('head.')}
    if 'prompt' in trainable:
        initial_prompt = trainable['prompt'].detach().clone()
    diagnose = mezo and 'eval_interval' in cfg
    if diagnose:
        coefficients = []
        initial_lora = {k: v.detach().clone() for k, v in trainable.items() if k.endswith(('.A', '.B'))}
    if mezo:
        trainable = {k: v.detach() for k, v in trainable.items()}
        sampler = Directions('mezo', seed, 1, 1)
    else:
        optimizer = adam(trainable, cfg)
    checkpoint = root/f'{seed}.pt'
    rows = report['runs'].setdefault(str(seed), [])
    if checkpoint.exists() and not cfg['meta']['smoke']:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['seed'] != seed or state['rows'][:len(rows)] != rows
                or state['trainable'].keys() != trainable.keys()):
            raise ValueError('Incompatible transfer checkpoint')
        rows = report['runs'][str(seed)] = state['rows']
        with torch.no_grad():
            for key, value in trainable.items():
                value.copy_(state['trainable'][key])
        if not mezo:
            optimizer.load_state_dict(state[optimizer_key])
        del state
    elif rows:
        raise FileNotFoundError(checkpoint)
    if not mezo:
        ops = make_ops(base, trainable, cfg)
    completed = rows[-1]['step'] if rows else 0
    samples = rows[-1]['train_samples'] if rows else 0
    if stream_factory is None:
        stream = training_stream(data, SimpleNamespace(batch_size=cfg['batch_size']), seed, completed)
    else:
        stream = stream_factory(data, cfg, seed, completed, target)
    for step in range(completed+1 if rows else 0, target+1):
        if step:
            epoch, owner, x, y = next(stream)
            x, y = x.to(cfg['device']), y.to(cfg['device'])
            if mezo:
                stats = mezo_step(spec, base, trainable, cfg, sampler, step, x, y)
                if diagnose:
                    coefficients.append(stats['coefficient'])
            else:
                optimizer.zero_grad(set_to_none=True)
                logits = predict(spec, ops, x, cfg)[0]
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
            if not evaluation_due(step, target, cfg):
                continue
        score = evaluate(spec, base, trainable, data['val'], cfg)
        if step and score.get('b_norm') == 0:
            raise ArithmeticError('No LoRA B update detected')
        gain = 100*(score['top1']-rows[0]['top1']) if rows else 0.
        row = dict(step=step, train_samples=samples, gain_pp=gain, **score)
        if mezo or 'weight_decay' in cfg:
            head_delta = torch.linalg.vector_norm(torch.stack(
                [(trainable[k].detach()-v).norm() for k, v in initial_head.items()])).item()
            if not math.isfinite(head_delta) or (step and head_delta == 0):
                raise ArithmeticError('Invalid classifier update')
            row.update(queries=(2 if mezo else 1)*step, head_delta_l2=head_delta)
        if 'prompt' in trainable:
            row['prompt_delta_l2'] = (trainable['prompt'].detach()-initial_prompt).norm().item()
        elif cfg.get('format') in SFT:
            row['backbone_delta_l2'] = torch.linalg.vector_norm(torch.stack([
                (v.detach()-base[k]).norm() for k, v in trainable.items()
                if not k.startswith('head.')])).item()
        if diagnose:
            record_stability(row, rows, coefficients, trainable, initial_lora)
            coefficients.clear()
        for key in ('prompt_delta_l2', 'backbone_delta_l2', 'lora_delta_l2'):
            if key in row and (not math.isfinite(row[key]) or (step and row[key] == 0)):
                raise ArithmeticError(f'Invalid {key}')
        snapshot = dict(config=cfg, seed=seed, rows=rows+[row],
                        trainable={k: v.detach() for k, v in trainable.items()})
        if not mezo:
            snapshot[optimizer_key] = optimizer.state_dict()
        save(checkpoint, snapshot)
        rows.append(row)
        log_progress(root, report)
        emit('step_evaluation', seed=seed, **row)


def summary(report):
    cfg = report['config']
    mezo = cfg.get('format') in ZERO_ORDER
    original = cfg['format'] in ORIGINAL_FORMATS.values()
    formats = ORIGINAL_FORMATS if original else FORMATS
    vitlite = cfg['format'] in VITLITE_FORMATS.values()
    if vitlite:
        formats = VITLITE_FORMATS
    method = next(name for name, fmt in formats.items() if fmt == cfg['format'])
    if original:
        print('原始 Google ViT-B/16 ImageNet-21K | G2 范围检查不适用')
    opt = 'MeZO' if mezo else 'AdamW' if 'weight_decay' in cfg else 'Adam'
    settings = ''.join(f" | {key}={cfg[key]:g}" for key in
                       ('rank', 'alpha', 'tokens', 'sigma', 'weight_decay') if key in cfg)
    name = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100',
            'tiny-imagenet': 'Tiny-ImageNet'}[cfg.get('dataset', 'cifar10')]
    if vitlite:
        name = 'ViTLite ' + name
    print(f"{name} {method} | {opt} | {report['status']} | BS={cfg['batch_size']}{settings}"
          f" | lr={cfg['lr']:g} | head_lr={cfg['head_lr']:g} "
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
            delta = ''.join(f" | {key} {last[key]:.6g}" for key in
                            ('b_norm', 'head_delta_l2', 'backbone_delta_l2', 'prompt_delta_l2') if key in last)
            audit = '' if original else f" | 验证越界 {last['failures']}"
            if vitlite:
                audit = f" | 初始越界 {rows[0]['out_of_range']} | 当前越界 {last['out_of_range']}"
            print(f"{seed} | 已保存 {last['step']} 步 | {rows[0]['top1']:.2%} → {last['top1']:.2%} "
                  f"| CE {last['loss']:.6f}{delta}{audit}")
        for row in rows:
            by_step.setdefault(row['step'], []).append(row)
    for step, rows in sorted(by_step.items()):
        acc = [r['top1'] for r in rows]
        spread = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        queries = f" | 训练批前向 {rows[0]['queries']}" if 'queries' in rows[0] else ''
        print(f"{step:5d} 步 | n={len(rows)} | 每种子样本 {rows[0]['train_samples']}{queries} "
              f"| Top-1 {statistics.mean(acc):.2%}{spread} "
              f"| CE {statistics.mean(r['loss'] for r in rows):.6f} "
              f"| 较初始 {statistics.mean(r['gain_pp'] for r in rows):+.3f} pp")


def run(a):
    method = a.stage.removesuffix('-smoke').removesuffix('-status')
    smoke = a.stage.endswith('-smoke')
    original = a.original_checkpoint is not None
    output = a.output/'original-vit-b16' if original else a.output
    root = output/(method + ('-smoke-v1' if smoke else '-v1'))
    path = root/'report.json'
    if a.stage.endswith('-status'):
        if path.exists():
            report = json.loads(path.read_text())
            if report['config'].get('dataset', 'cifar10') != a.dataset:
                raise ValueError(f'Dataset mismatch in {path}')
            summary(report)
        else:
            print(f'未找到正式报告 {path}')
        return
    torch.set_float32_matmul_precision('highest')
    if a.dataset == 'tiny-imagenet':
        from .tiny_imagenet import prepare_tiny
        spec, params, data, meta = prepare_tiny(a, smoke, original_checkpoint=a.original_checkpoint)
        expected = [26667, 26667, 26666, 10000]
    else:
        spec, params, data, meta = prepare(a, smoke, dataset=a.dataset, original_checkpoint=a.original_checkpoint)
        expected = [13334, 13333, 13333, 5000]
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if not smoke and sizes + [len(data['val'])] != expected:
        raise ValueError('Unexpected train/validation split')
    cfg = dict(format=(ORIGINAL_FORMATS if original else FORMATS)[method],
               meta=meta, device=a.device, batch_size=4,
               lr=a.lr, head_lr=a.head_lr, eval_batch=a.eval_batch,
               steps_per_epoch=sum(math.ceil(n/4) for n in sizes))
    if 'lora' in method:
        cfg.update(rank=a.rank, alpha=a.alpha)
    if cfg['format'] in PROMPTS:
        cfg.update(tokens=3, prompt_std=.05)
    if cfg['format'] in ZERO_ORDER:
        cfg.update(sigma=a.sigma)
    elif method != 'lora':
        cfg.update(weight_decay=a.weight_decay)
    if a.dataset != 'cifar10':
        cfg['dataset'] = a.dataset
    target = transfer_steps(cfg['steps_per_epoch'], dataset=a.dataset, smoke=smoke, pilot=a.pilot)
    seeds = SEEDS[:1] if smoke or a.pilot else SEEDS
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A smoke test must actually measure this device, even after an earlier run.
        report = dict(config=cfg, runs={})
        if not smoke and path.exists():
            report = json.loads(path.read_text())
            if report['config'] != cfg:
                raise ValueError(f'Incompatible transfer run at {path}. Use a separate output directory.')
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[name+suffix for name in FORMATS
                                          for suffix in ('', '-smoke', '-status')])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--student', type=Path)
    source.add_argument('--original-checkpoint', type=Path)
    for key in ('archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--dataset', choices=['cifar10', 'cifar100', 'tiny-imagenet'], default='cifar10')
    parser.add_argument('--pilot', action='store_true', help='one seed, one epoch on CIFAR-100 or 1200 steps otherwise')
    parser.add_argument('--rank', type=int)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--head-lr', type=float,
                        help='defaults to --lr for MeZO and 1e-3 for first-order methods')
    parser.add_argument('--sigma', type=float, help='MeZO perturbation scale (default 1e-3)')
    parser.add_argument('--weight-decay', type=float, help='AdamW only (default 0.01)')
    args = parser.parse_args(argv)
    method = args.stage.removesuffix('-smoke').removesuffix('-status')
    if args.original_checkpoint is not None and method not in ORIGINAL_FORMATS:
        parser.error('--original-checkpoint only supports sft, pt and lora-adamw')
    if args.dataset == 'tiny-imagenet' and args.original_checkpoint is None:
        parser.error('Tiny-ImageNet baselines require --original-checkpoint')
    mezo = FORMATS[method] in ZERO_ORDER
    if 'lora' not in method and (args.rank is not None or args.alpha is not None):
        parser.error('--rank and --alpha only apply to LoRA')
    if args.rank is None:
        args.rank = 4
    if args.alpha is None:
        args.alpha = 4.
    if args.lr is None:
        args.lr = {'sft': 1e-5, 'pt': 1e-3}.get(method, 1e-4)
    if not mezo and method != 'lora':
        if args.weight_decay is None:
            args.weight_decay = .01
        if not 0 <= args.weight_decay < math.inf:
            parser.error('weight decay must be nonnegative and finite')
    elif args.weight_decay is not None:
        parser.error('--weight-decay only applies to AdamW')
    if args.head_lr is None:
        args.head_lr = args.lr if mezo else 1e-3
    if mezo:
        if args.sigma is None:
            args.sigma = 1e-3
        if not 0 < args.sigma < math.inf:
            parser.error('sigma must be positive and finite')
    elif args.sigma is not None:
        parser.error('--sigma only applies to MeZO')
    if min(args.eval_batch, args.rank) < 1 or not all(
            0 < v < math.inf for v in (args.lr, args.head_lr, args.alpha)):
        parser.error('batch size, rank, learning rates and alpha must be positive and finite')
    return args


if __name__ == '__main__':
    run(parse_args())
