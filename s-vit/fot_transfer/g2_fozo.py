"""Paired supervised forward-only transfer from random CIFAR classifiers."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps
from training.model import forward_blocks, forward_prefix
from .calibrate import emit
from .data import digest
from .full_zo import Directions
from .g2_cifar import prepare
from .grid_fot import training_stream


ARMS = ('lozo_head', 'fozo_head', 'fozo_joint')
SEEDS = (20261107, 20261108, 20261109)


def initialize(spec, cfg, seed, device):
    """Independent RNG streams. All three arms start with identical head values."""
    gen = torch.Generator().manual_seed(seed)
    head = dict(weight=torch.randn(spec['classes'], spec['dim'], generator=gen)*cfg['head_std'],
                bias=torch.zeros(spec['classes']))
    states = {name: {k: v.clone().to(device) for k, v in head.items()} for name in ARMS}
    gen.manual_seed(seed + 100)
    prompt = torch.randn(cfg['tokens'], spec['dim'], generator=gen)*cfg['prompt_std']
    states['fozo_joint']['prompt'] = prompt.to(device)
    return states


def encode(spec, ops, images, prompt=None):
    """Insert shallow tokens after positions. Keep the original G2 and pre-LN blocks."""
    zero = images.new_zeros(spec['patches'], spec['dim'])
    tokens = forward_prefix(spec, ops, images, zero, 0)
    if ops.prompt_tokens != (0 if prompt is None else len(prompt)):
        raise ValueError('prompt count mismatch')
    if prompt is not None:
        prefix = prompt.unsqueeze(0).expand(len(images), -1, -1)
        tokens = torch.cat((tokens[:, :1], prefix, tokens[:, 1:]), dim=1)
    tokens = forward_blocks(spec, ops, tokens, 0, len(spec['blocks']))
    ops.check(tokens, 64, 'final_norm_input')
    return ops.norm(tokens, 'norm', spec['norm_eps'])[:, 0]


def linear(head, features):
    return F.linear(features, head['weight'], head['bias'])


def make_samplers(seed, cfg):
    # Unstructured independent Gaussians for FOZO. The prompt never consumes
    # draws from the classifier stream. Refresh LOZO bases at steps 1, 100, ...
    return (Directions('lozo', seed, cfg['lozo_rank'], cfg['lozo_interval']), Directions('mezo', seed, 1, 1),
            Directions('mezo', seed + 100, 1, 1))


@torch.no_grad()
def paired_step(spec, ops, states, samplers, images, labels, cfg, step):
    lozo, gaussian, tokens = samplers
    h = cfg['head_sigma']
    p = cfg['prompt_sigma']
    shared = encode(spec, ops[0], images)
    directions = {'lozo_head': lozo.sample(states['lozo_head'], step),
                  'fozo_head': gaussian.sample(states['fozo_head'], step)}
    directions['fozo_joint'] = dict(directions['fozo_head'],
                                    **tokens.sample({'prompt': states['fozo_joint']['prompt']}, step))
    losses = []
    for name in ARMS:
        for sign in (1, -1):
            perturbed = {k: torch.add(v, directions[name][k], alpha=sign*(p if k == 'prompt' else h))
                         for k, v in states[name].items()}
            features = shared if name != 'fozo_joint' else encode(spec, ops[1], images, perturbed['prompt'])
            losses.append(F.cross_entropy(linear(perturbed, features), labels))
    # A single plus/minus difference drives both parameter groups in the joint arm.
    paired = torch.stack(losses).reshape(-1, 2)
    deltas = (paired[:, 0]-paired[:, 1]).tolist()
    if not all(math.isfinite(d) for d in deltas):
        raise ArithmeticError(f'nonfinite loss difference at step {step}')
    for name, delta in zip(ARMS, deltas):
        for key, value in states[name].items():
            rate = cfg['prompt_lr']/p if key == 'prompt' else cfg['head_lr']/h
            divisor = lozo.rank if name == 'lozo_head' else 1
            value.add_(directions[name][key], alpha=-.5*delta*rate/divisor)
    return dict(zip(ARMS, deltas))


def validation_features(spec, params, data, cfg, prompt=None):
    ops = StudentOps(params, audit=True, prompt_tokens=0 if prompt is None else len(prompt))
    features, labels = [], []
    for x, y in data.chunks(cfg['eval_batch']):
        features.append(encode(spec, ops, x.to(cfg['device']), prompt))
        labels.append(y)
    return torch.cat(features), torch.cat(labels).to(cfg['device']), ops.report()['failures']


def score(head, features, labels):
    logits = linear(head, features)
    ce = F.cross_entropy(logits, labels).item()
    if not math.isfinite(ce):
        raise ArithmeticError('nonfinite validation loss')
    hits = logits.argmax(1).eq(labels)
    n = int(hits.sum())
    return dict(correct=n, samples=len(labels), top1=n/len(labels), loss=ce), hits


def evaluate(spec, params, val, frozen, states, initial, cfg):
    clean, labels, failures = frozen
    prompted, y, prompt_failures = validation_features(spec, params, val, cfg, states['fozo_joint']['prompt'])
    if not torch.equal(labels, y):
        raise ValueError('validation order changed')
    scores, hits = {}, {}
    for name in ARMS:
        x = prompted if name == 'fozo_joint' else clean
        scores[name], hits[name] = score(states[name], x, labels)
        scores[name]['head_delta_l2'] = math.sqrt(sum(
            float((states[name][k]-initial[name][k]).square().sum()) for k in ('weight', 'bias')))
    joint = states['fozo_joint']
    removed, _ = score(joint, clean, labels)
    control, treatment = hits['fozo_head'], hits['fozo_joint']
    return dict(scores=scores, joint_without_prompt=removed,
                prompt_delta_l2=float((joint['prompt']-initial['fozo_joint']['prompt']).norm()),
                wrong_to_correct=int((~control & treatment).sum()),
                correct_to_wrong=int((control & ~treatment).sum()),
                failures=dict(clean=failures, prompted=prompt_failures))


def show(report):
    print('FOZO', report['status'], '|', '目标步数', report['config']['targets'][-1],
          '| 种子', report['config']['seeds'])
    if report.get('progress'):
        print('进度', report['progress'])
    if report.get('error'):
        print('异常', report['error'])
    grouped = {}
    for run in report['runs']:
        for row in run['observations']:
            grouped.setdefault(row['step'], []).append(row)
        if run['observations']:
            last = run['observations'][-1]
            print(run['seed'], '已保存', last['step'],
                  ' '.join(f"{k} {v['top1']:.2%}" for k, v in last['scores'].items()),
                  '提示 L2 变化', round(last['prompt_delta_l2'], 6), '验证越界', last['failures'])
    for step, rows in sorted(grouped.items()):
        if len(rows) != len(report['runs']):
            continue
        print(f"第 {step} 步 | 每种子样本 {rows[0]['samples']} | 每组训练损失查询 {2*step}")
        for name in ARMS:
            scores = [r['scores'][name] for r in rows]
            values = [s['top1'] for s in scores]
            std = f" ± {statistics.stdev(values):.2%}" if len(values)>1 else ''
            start = statistics.mean(r['scores'][name]['top1'] for r in grouped[0])
            mean = statistics.mean(values)
            ce = statistics.mean(s['loss'] for s in scores)
            print(f'  {name:12s} Top-1 {mean:.2%}{std} | CE {ce:.6f} | 较各自初始 {100*(mean-start):+.2f} pp')
        gains = [round(100*(r['scores']['fozo_joint']['top1']-r['scores']['fozo_head']['top1']), 5)
                 for r in rows]
        removed = statistics.mean(r['joint_without_prompt']['top1'] for r in rows)
        print(f'  联合组较 FOZO 单头 {statistics.mean(gains):+.3f} pp {gains} | 联合头移除提示 {removed:.2%}')


def restore(root, run, spec, cfg):
    seed = run['seed']
    states = initialize(spec, cfg, seed, cfg['device'])
    if not run['observations']:
        return states, 0, 0
    last = run['observations'][-1]
    path = root / last['file']
    if digest(path) != last['sha256']:
        raise ValueError('FOZO checkpoint checksum mismatch')
    obj = torch.load(path, weights_only=True, map_location=cfg['device'])
    if obj['config'] != cfg or obj['seed'] != seed or obj['step'] != last['step']:
        raise ValueError('FOZO checkpoint mismatch')
    return obj['states'], last['step'], last['samples']


def advance(root, report, run, target, spec, params, data, frozen, args):
    if run['observations'] and run['observations'][-1]['step'] >= target:
        return
    cfg, seed = report['config'], run['seed']
    states, completed, samples = restore(root, run, spec, cfg)
    init = initialize(spec, cfg, seed, cfg['device'])
    samplers = make_samplers(seed, cfg)
    ops = StudentOps(params), StudentOps(params, prompt_tokens=cfg['tokens'])
    stream = training_stream(data, args, seed, completed)
    emit('stage_started', seed=seed, completed=completed, target=target)
    for step in range(completed+1, target+1):
        _, owner, x, y = next(stream)
        deltas = paired_step(spec, ops, states, samplers, x.to(args.device), y.to(args.device), cfg, step)
        samples += len(y)
        if step == 1 or step % 100 == 0 or step == target:
            report['progress'] = dict(seed=seed, target=target, step=step, samples=samples, owner=owner)
            write_json(root/'report.json', report)
            emit('training_progress', **report['progress'], deltas=deltas)
    metrics = evaluate(spec, params, data['val'], frozen, states, init, cfg)
    if target and (metrics['prompt_delta_l2'] == 0 or any(
            score['head_delta_l2'] == 0 for score in metrics['scores'].values())):
        raise ArithmeticError('no measurable head or prompt update')
    path = root / f'{seed}-step-{target:06d}.pt'
    save(path, dict(config=cfg, seed=seed, step=target, states=states))
    row = dict(step=target, samples=samples, loss_queries_per_arm=2*target,
               shared_clean_backbone_calls=target, joint_backbone_calls=2*target,
               file=path.name, sha256=digest(path), **metrics)
    run['observations'].append(row)
    report.pop('progress', None)
    write_json(root/'report.json', report)
    emit('step_evaluation', seed=seed, **row)


@torch.no_grad()
def panel(root, args, spec, params, data, meta):
    smoke = args.stage == 'fozo-smoke'
    epoch = sum(math.ceil(len(data[f'party-{i}'])/args.batch_size) for i in range(3))
    targets = [0, 2] if smoke else sorted(
        {s for s in (0, 400, 1200, 2400, 4800, 7200) if s < epoch}
        | {epoch*i for i in range(1, args.epochs+1)})
    scale = meta['residual_scale']
    cfg = dict(format=f'g2_fozo_{args.dataset}_v1', meta=meta, device=args.device, batch_size=args.batch_size,
               eval_batch=args.eval_batch, targets=targets, seeds=list(SEEDS[:1] if smoke else SEEDS),
               tokens=3, head_std=.001, head_sigma=.001, head_lr=.0001,
               prompt_std=.05*scale, prompt_sigma=.01*scale, prompt_lr=.001*scale**2,
               lozo_rank=4, lozo_interval=100, official_test_read=False, public_head_used=False)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('different inputs or settings, choose a fresh --run-name')
        if report['status'] == 'completed':
            return show(report)
    else:
        report = dict(config=cfg, runs=[dict(seed=s, observations=[]) for s in cfg['seeds']])
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)
    # No ImageNet head or public CIFAR probe can enter the forward pass.
    backbone = {k: v.to(args.device, dtype=torch.float32) for k, v in params.items()
                if not k.startswith('head.')}
    try:
        frozen = validation_features(spec, backbone, data['val'], cfg)
        for target in targets:
            for run in report['runs']:
                advance(root, report, run, target, spec, backbone, data, frozen, args)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report['status'] = 'completed'
    write_json(path, report)
    show(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['fozo', 'fozo-smoke', 'fozo-status'])
    p.add_argument('--dataset', choices=['cifar10', 'cifar100'], default='cifar10')
    for key in ('student', 'archive', 'splits', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--eval-batch', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--run-name', default='fozo-random-v1')
    a = p.parse_args()
    if min(a.eval_batch, a.batch_size, a.epochs) < 1 or Path(a.run_name).name != a.run_name or a.run_name in ('', '..'):
        p.error('expected positive counts and a simple run name')
    root = a.output / a.run_name
    if a.stage == 'fozo-status':
        path = root/'report.json'
        if not path.exists():
            print('未找到正式实验', path)
            return
        return show(json.loads(path.read_text()))
    if a.stage == 'fozo-smoke':
        root = root/'smoke'
    spec, params, data, meta = prepare(a, a.stage == 'fozo-smoke', dataset=a.dataset)
    panel(root, a, spec, params, data, meta)


if __name__ == '__main__':
    main()
