"""Plaintext transfer of the ImageNet feature-distilled hAttention ViT-B/16."""
import argparse
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import checked, save
from hattention.imagenet_data import write_json
from hattention.rescale_imagenet import SCALES, convert
from hattention.vit21k import (CIFAR_G2_FORMAT, IMAGENET_FORMAT, StudentOps, classify,
                              is_residual, layout, validate)
from .calibrate import emit, fit_public_head
from .common import load_data
from .data import CifarData, balanced_subset, digest, make_splits
from .full_zo import Directions, update
from .full_zo_study import delta_norms
from .grid_fot import training_stream
from .vit21k_head_zo import train as fit_zo_head
from .vit21k_probe import CHECKPOINT_SHA256, transform


class Images(CifarData):
    def raw_image(self, index):
        """RGB uint8 in CHW order, before either random cropping or validation resize."""
        return self.images[index]

    def sample(self, i):
        index = self.indices[i]
        return transform(self.raw_image(index)), int(self.labels[index])


def load_source(path, smoke, *, classes=10):
    if classes not in (10, 100, 200):
        raise ValueError('expected CIFAR-10, CIFAR-100 or Tiny-ImageNet')
    report = json.loads((path / 'distill.json').read_text())
    src = report['source']
    comparison = src.get('comparison', {})
    if (report['status'] != 'completed' or src['dataset'] != 'ImageNet-1K'
            or src['checkpoint_sha256'] != CHECKPOINT_SHA256
            or comparison.get('mode') != 'feature' or not comparison.get('frozen_head')
            or (src['settings']['smoke'] and not smoke)):
        raise ValueError('Expected a completed ImageNet feature student, not a smoke model for formal runs')
    scale = report['calibration']['residual_scale']
    if not 0 < scale <= 1:
        raise ValueError('invalid residual scale')
    model = path / 'best.pt'
    sha = digest(model)
    epoch = report['selected']['epoch']
    if (path / 'report.json').exists():
        audit = json.loads((path / 'report.json').read_text())
        if audit['student_sha256'] != sha or audit['selected_epoch'] != epoch:
            raise ValueError('ImageNet audit and selected feature checkpoint differ')
    obj = checked(model, src)
    if obj['format'] != IMAGENET_FORMAT or obj['epoch'] != epoch:
        raise ValueError('expected selected unscaled ImageNet feature checkpoint')
    # Same deterministic transformation as feature-g2 audit, without needing ImageNet.
    spec, params = convert(obj['spec'], obj['params'])
    blocks = spec['blocks']
    spec = layout([b['paths'] for b in blocks], classes, gelu_mus=[b['gelu_mu'] for b in blocks])
    params.update({'head.weight': torch.zeros(classes, spec['dim']), 'head.bias': torch.zeros(classes)})
    validate(spec, params)
    meta = dict(student_sha256=sha, student_epoch=epoch, residual_scale=scale,
                backbone=spec['source'], gelu_mu=[b['gelu_mu'] for b in blocks],
                resize='224 bilinear', mean=.5, std=.5, smoke=smoke)
    return spec, params, meta


class ScaledDirections(Directions):
    """Sample in coordinates before residual calibration and G2 rescaling."""
    def __init__(self, method, seed, residual_scale):
        super().__init__(method, seed, 4 if method == 'lozo' else 1, 100 if method == 'lozo' else 1)
        self.residual_scale = residual_scale

    def sample(self, params, step):
        directions = super().sample(params, step)
        for key, z in directions.items():
            if is_residual(key):
                z.mul_(self.residual_scale)
        for i, scale in SCALES.items():
            for suffix in ('fc1.weight', 'fc1.bias'):
                directions[f'b{i}.{suffix}'].mul_(scale)
            directions[f'b{i}.fc2.weight'].div_(scale)
        return directions


class ScaledLOZO(ScaledDirections):
    def __init__(self, seed, residual_scale):
        super().__init__('lozo', seed, residual_scale)


@torch.no_grad()
def extract(spec, params, data, batch, name):
    ops = StudentOps(params, audit=True)
    device = params['cls'].device
    features, labels = [], []
    count = 0
    for x, y in data.chunks(batch):
        _, cls = classify(spec, ops, x.to(device))
        features.append(cls.contiguous().cpu().double())
        labels.append(y)
        count += len(y)
        if count == len(data) or count // 500 != (count-len(y)) // 500:
            emit('feature_progress', split=name, samples=count, total=len(data))
    return (torch.cat(features), torch.cat(labels)), ops.report()


def probe(a, spec, params, data, meta, root):
    config = SimpleNamespace(epochs=2 if meta['smoke'] else 20, lr=.01, seed=20261109,
                             train_batch_size=128)
    cache, ranges = {}, {}
    for split in ('public', 'val'):
        cache[split], ranges[split] = extract(spec, params, data[split], a.eval_batch, split)
    best, epochs = fit_public_head(*cache['public'], *cache['val'], config)
    cache.update(meta=meta, weight=best['weight'], bias=best['bias'])
    save(root / 'probe.pt', cache)
    row = epochs[best['epoch']-1]
    write_json(root / 'probe.json', dict(meta=meta, config=vars(config), epochs=epochs,
               selected=row, ranges=ranges, sha256=digest(root / 'probe.pt')))
    emit('probe_complete', selected=row, failures={k: v['failures'] for k, v in ranges.items()})
    return cache


def cached_probe(root, meta):
    info = json.loads((root / 'probe.json').read_text())
    path = root / 'probe.pt'
    if info['meta'] != meta or info['sha256'] != digest(path):
        raise ValueError('different student, split or probe cache. Use a new G2_CIFAR_OUT')
    cache = torch.load(path, map_location='cpu', weights_only=True)
    if cache['meta'] != meta:
        raise ValueError('probe metadata mismatch')
    return cache


def head(cache, root):
    smoke = cache['meta']['smoke']
    config = SimpleNamespace(steps=10 if smoke else 20000, batch_size=64, sigma=.001,
                             rank=4, interval=100, lr=1e-4)
    seeds = [20261108] if smoke else [20261108, 20261109, 20261110]
    rows = [fit_zo_head(cache, config, seed, root) for seed in seeds]
    scores = [r['final']['top1'] for r in rows]
    summary = dict(top1=statistics.mean(scores), std=statistics.stdev(scores) if len(scores) > 1 else None)
    write_json(root / 'head.json', dict(meta=cache['meta'], config=vars(config), runs=rows, **summary))
    emit('head_complete', **summary)


def metrics(params, val):
    x, y = val
    logits = F.linear(x, params['head.weight'].cpu().double(), params['head.bias'].cpu().double())
    correct = int((logits.argmax(1) == y).sum())
    return dict(samples=len(y), correct=correct, top1=correct/len(y),
                loss=float(F.cross_entropy(logits, y)))


@torch.no_grad()
def full(a, spec, params, data, cache, root):
    meta = cache['meta']
    for key in ('weight', 'bias'):
        params['head.'+key] = cache[key].to(params['cls'])
    initial = metrics(params, cache['val'])
    sampler = ScaledLOZO(a.seed, meta['residual_scale'])
    config = dict(seed=a.seed, steps=a.steps, rank=sampler.rank, interval=sampler.interval,
                  batch_size=4, sigma=a.sigma, lr=a.lr, eval_every=a.eval_every)
    report = dict(meta=meta, config=config, status='running', initial=initial, observations=[],
                  trainable_parameters=sum(p.numel() for p in params.values()),
                  selected_step=0, selected=initial)
    path = root / 'report.json'
    write_json(path, report)
    emit('full_started', **report)
    ops = StudentOps(params)
    zero = params['cls'].new_zeros(spec['patches'], spec['dim'])
    stream = training_stream(data, SimpleNamespace(batch_size=4), a.seed, 0)
    samples = 0
    for step in range(1, a.steps+1):
        _, owner, x, y = next(stream)
        plus, minus, c = update(spec, ops, x.to(a.device), y.to(a.device), zero,
                                sampler, step, a.sigma, a.lr)
        samples += len(y)
        if step == 1 or step % 50 == 0 or step == a.steps:
            emit('training_progress', step=step, owner=owner, samples=samples, queries=2*step,
                 plus=plus, minus=minus, coefficient=c)
        if step % a.eval_every and step != a.steps:
            continue
        val, ranges = extract(spec, ops.params, data['val'], a.eval_batch, 'val')
        score = metrics(ops.params, val)
        delta = delta_norms(ops.params, params)
        row = dict(step=step, samples=samples, queries=2*step, validation=score,
                   gain_pp=100*(score['top1']-initial['top1']), parameter_delta_l2=delta,
                   failures=ranges['failures'])
        emit('step_evaluation', **row)
        report['observations'].append(dict(**row, sites=ranges['sites']))
        best = report['selected']
        if (score['top1'], -score['loss']) > (best['top1'], -best['loss']):
            report.update(selected_step=step, selected=score)
            validate(spec, ops.params)
            save(root / 'best.pt', dict(format=CIFAR_G2_FORMAT, source=meta, spec=spec,
                 params={k: v.cpu() for k, v in ops.params.items()}, step=step, config=config))
        write_json(path, report)
    if not all(v > 0 for v in delta.values()):
        raise ArithmeticError('no measurable update to backbone or classifier')
    report['status'] = 'completed'
    write_json(path, report)
    emit('full_complete', selected_step=report['selected_step'], selected=report['selected'],
         report=str(path))


def status(root):
    print('Results', root)
    for path in sorted(root.glob('*.json')):
        info = json.loads(path.read_text())
        if path.name == 'probe.json':
            print('Frozen + Adam', info['selected'])
        elif path.name == 'head.json':
            spread = '' if info['std'] is None else f" ± {info['std']:.2%}"
            print(f"Frozen + LOZO {info['top1']:.2%}{spread}", [r['final'] for r in info['runs']])
    for path in sorted(root.glob('full-*/report.json')):
        info = json.loads(path.read_text())
        print(path.parent.name, info['status'], 'initial', info['initial'])
        for row in info['observations']:
            v = row['validation']
            print(f"step {row['step']} | queries {row['queries']} | Top-1 {v['top1']:.2%} "
                  f"| CE {v['loss']:.6f} | gain {row['gain_pp']:+.2f} pp "
                  f"| delta L2 {row['parameter_delta_l2']} | failures {row['failures']}")
        print('selected', info['selected_step'], info['selected'])


def transfer_steps(steps_per_epoch, *, dataset, smoke, pilot):
    if smoke:
        return 2
    if pilot:
        return steps_per_epoch if dataset == 'cifar100' else 1200
    return 5 * steps_per_epoch


def prepare(a, smoke, *, dataset='cifar10', original_checkpoint=None):
    """Share transforms and splits across the G2 student and original ViT baselines."""
    torch.set_num_threads(1)
    if dataset == 'cifar100':
        from .cifar100 import prepare_data
        archive, split = prepare_data(a.archive, a.splits)
        groups = dict(split['indices'])
        classes = 100
    elif dataset == 'cifar10':
        archive, split, _ = load_data(a.archive, a.splits, include_test=False)
        groups = make_splits(archive['train'][1], 500, 500, 20261109)
        if any(split['indices'][name] != ids for name, ids in groups.items()):
            raise ValueError('expected CIFAR-10 transfer split v1 (seed 20261109)')
        classes = 10
    else:
        raise ValueError('unknown transfer dataset')
    if original_checkpoint is None:
        spec, params, meta = load_source(a.student, smoke, classes=classes)
    else:
        from .vit21k_original import load_original
        spec, params, meta = load_original(original_checkpoint, smoke, classes=classes)
    labels = archive['train'][1]
    if smoke:
        for key in ('public', 'val'):
            groups[key] = balanced_subset(groups[key], labels, max(40, classes), classes=classes)
    data = {k: Images(archive, 'train', ids, 224) for k, ids in groups.items()}
    meta.update(split_sha256=digest(a.splits), archive_sha256=archive['archive_sha256'],
                classes=split['classes'], official_test_read=False, plaintext=True)
    return spec, params, data, meta


def run(a):
    if a.stage == 'status':
        if not (a.output / 'probe.json').exists() and (a.output / 'smoke').exists():
            status(a.output / 'smoke')
        else:
            status(a.output)
        return
    smoke = a.stage == 'smoke'
    root = a.output / 'smoke' if smoke else a.output
    if smoke:
        a.steps = a.eval_every = 2
    spec, params, data, meta = prepare(a, smoke)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if a.stage != 'head':
        params = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    if (root / 'probe.json').exists():
        cache = cached_probe(root, meta)
        emit('probe_reused', path=str(root / 'probe.pt'))
    elif a.stage in ('smoke', 'probe', 'all'):
        cache = probe(a, spec, params, data, meta, root)
    else:
        raise FileNotFoundError('run probe first')
    if a.stage in ('head', 'all', 'smoke'):
        if not (root / 'head.json').exists():
            head(cache, root)
        elif json.loads((root / 'head.json').read_text())['meta'] != meta:
            raise ValueError('different head experiment. Use a new G2_CIFAR_OUT')
    if a.stage in ('full', 'all', 'smoke'):
        dest = root / f'full-{a.seed}-{a.steps}-lr{a.lr}-s{a.sigma}-eval{a.eval_every}'
        if (dest / 'report.json').exists():
            prev = json.loads((dest / 'report.json').read_text())
            if prev['status'] == 'completed' and prev['meta'] == meta:
                emit('full_reused', report=str(dest / 'report.json'))
                status(root)
                return
        if dest.exists():
            raise FileExistsError(f'Incomplete or incompatible run at {dest}. Use a new G2_CIFAR_OUT.')
        dest.mkdir(mode=0o700)
        full(a, spec, params, data, cache, dest)
    status(root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['smoke', 'probe', 'head', 'full', 'all', 'status'])
    for key in ('student', 'archive', 'splits', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--eval-batch', type=int, default=16)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--seed', type=int, default=20261108)
    p.add_argument('--sigma', type=float, default=1e-4)
    p.add_argument('--lr', type=float, default=1e-7)
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.eval_batch) < 1 or not all(
            0 < v < math.inf for v in (args.sigma, args.lr)):
        p.error('steps, eval intervals, batch size, sigma and lr must be positive and finite')
    run(args)
