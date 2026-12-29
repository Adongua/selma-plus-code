"""Compare whole-head and disjoint class-block finite differences on frozen G2 features."""
import argparse
import fcntl
from itertools import islice
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from . import g2_cifar100_multiq as mq
from .calibrate import emit
from .data import digest
from .epoch_compare import epoch_batches
from .g2_cifar100_diagnose import BS, Cached, SPLITS
from .g2_fozo import SEEDS, initialize, score


def experiments():
    # One direction matrix per repeat. Its rows are partitioned, not duplicated.
    arms = {}
    for label, lr, beta, budgets in [('sgd', mq.LR, 0., (1, 4, 16, 64, 100)),
                                     ('mom', .0003, .9, (64, 100))]:
        for q in budgets:
            arms[f'{label}_dense{q}'] = dict(groups=1, repeats=q, lr=lr, beta=beta)
            if q > 1:
                arms[f'{label}_block{q}'] = dict(groups=q, repeats=1, lr=lr, beta=beta)
    arms['mom_row4'] = dict(groups=100, repeats=4, lr=.0003, beta=.9)
    return arms


class ProbePlan:
    """Batch the loss evaluations while keeping each arm's center and SGD state separate."""

    def __init__(self, arms, heads):
        device, classes = heads.device, heads.size(1)
        dense, blocks = [], []
        for i, arm in enumerate(arms.values()):
            k, r = arm['groups'], arm['repeats']
            if not 1 <= k <= classes or r < 1:
                raise ValueError('Invalid number of class groups or repeats')
            (dense if k == 1 else blocks).append((i, k, r))
        self.width = max(a['repeats'] for a in arms.values())
        self.lr = heads.new_tensor([a['lr'] for a in arms.values()])[:, None, None]
        self.beta = heads.new_tensor([a['beta'] for a in arms.values()])[:, None, None]
        self.inverse = torch.tensor([i for i, _, _ in dense + blocks], device=device).argsort()

        # Each full direction contributes its signed slope / q to its own arm.
        self.dense_count = sum(r for _, _, r in dense)
        centers, directions, dense_indices = [], [], []
        for i, _, r in dense:
            # Padded slots use a zero sentinel at the start of the slope vector.
            dense_indices.append([len(centers)+t+1 for t in range(r)] + [0]*(self.width-r))
            centers.extend([i]*r)
            directions.extend(range(r))
        self.dense_indices = torch.tensor(dense_indices, device=device)
        self.dense_counts = heads.new_tensor([r for _, _, r in dense])[:, None]

        # Each class belongs to exactly one group per repeat. A shared random
        # permutation changes membership every step without looking at labels.
        masks, row_indices, repeats, block_mix = [], [], [], []
        for j, (i, k, r) in enumerate(blocks):
            assignment = torch.arange(classes)*k//classes
            mask = torch.arange(k)[:, None] == assignment
            for t in range(r):
                row_indices.append(assignment + len(centers))
                centers.extend([i]*k)
                directions.extend([t]*k)
                masks.append(mask)
                repeats.append(t)
                weights = torch.zeros(len(blocks), dtype=heads.dtype)
                weights[j] = 1/r
                block_mix.append(weights)
        self.centers = torch.tensor(centers, device=device)
        self.directions = torch.tensor(directions, device=device)
        self.masks = torch.cat(masks).to(device)
        self.row_indices = torch.stack(row_indices).to(device)
        self.repeats = torch.tensor(repeats, device=device)
        self.block_mix = torch.stack(block_mix, 1).to(device)

    @torch.no_grad()
    def estimate(self, heads, z, x, y, permutation, sigma):
        # x has a trailing 1 for the bias. Every row block can reuse the
        # projection of the full perturbation, since H(W +/- sigma Z)^T is affine.
        def project(matrices):
            return F.linear(x, matrices.flatten(0, 1)).view(len(x), len(matrices), -1).transpose(0, 1)

        base = project(heads).index_select(0, self.centers)
        delta = project(z).index_select(0, self.directions)
        delta[self.dense_count:].mul_(self.masks.index_select(1, permutation)[:, None, :])
        # Form both losses in double precision, especially for non-target rows.
        base, delta = base.double(), delta.double()*sigma
        pair = torch.stack((base+delta, base-delta))
        losses = F.cross_entropy(pair.flatten(0, 2), y.repeat(2*len(base)), reduction='none')
        plus, minus = losses.view(2, len(base), len(y)).mean(-1)
        slopes = ((plus-minus)/(2*sigma)).to(z.dtype)

        # Overlapping estimates are averaged. Disjoint blocks are concatenated
        # without a 1/k factor: each row has only r draws, not k*r draws.
        dense = F.pad(slopes, (1, 0)).index_select(0, self.dense_indices.flatten())
        full = (dense.view_as(self.dense_indices)/self.dense_counts) @ z.flatten(1)
        ids = self.row_indices.index_select(1, permutation)
        rows = slopes.index_select(0, ids.flatten()).view_as(ids)
        blocks = self.block_mix @ (rows[..., None]*z.index_select(0, self.repeats)).flatten(1)
        return torch.cat((full, blocks)).index_select(0, self.inverse).view_as(heads)

    @torch.no_grad()
    def update(self, heads, velocity, z, x, y, permutation, sigma):
        gradient = self.estimate(heads, z, x, y, permutation, sigma)
        velocity.mul_(self.beta).add_(gradient)
        heads.addcmul_(velocity, self.lr, value=-1.)


def evaluate(heads, arms, val, step):
    if not torch.isfinite(heads).all():
        raise ArithmeticError('Nonfinite classifier')
    scores = {}
    for (name, arm), h in zip(arms.items(), heads):
        metrics, _ = score(mq.unpack(h), val.x, val.y)
        k, r = arm['groups'], arm['repeats']
        scores[name] = dict(**metrics, loss_queries=2*k*r*step, center_projections=step,
                            direction_projections=r*step)
    return scores


@torch.no_grad()
def initial_noise(plan, heads, data, seed, cfg):
    """Estimate trace of the conditional covariance from independent probe pairs."""
    rng = torch.Generator(device=heads.device).manual_seed(seed*1000+300)
    z = heads.new_empty(plan.width, *heads.shape[1:])
    variance = heads.new_zeros(len(heads), dtype=torch.double)
    count = 0
    for _, x, y in islice(epoch_batches(data, 1, BS, seed), cfg['noise_batches']):
        x, y = x.to(heads.device), y.to(heads.device)
        estimates = []
        for _ in range(2):
            z.normal_(generator=rng)
            order = torch.randperm(heads.size(1), device=heads.device, generator=rng)
            estimates.append(plan.estimate(heads, z, x, y, order, cfg['sigma']))
        variance += .5*(estimates[0]-estimates[1]).double().square().sum((1, 2))
        count += 1
    if not count or not torch.isfinite(variance).all():
        raise ArithmeticError('Invalid initial variance diagnostic')
    result = {}
    for (name, arm), v in zip(cfg['arms'].items(), (variance/count).tolist()):
        k, r = arm['groups'], arm['repeats']
        result[name] = dict(variance=v, batches=count, loss_queries=4*k*r*count,
                            center_projections=2*count, direction_projections=2*r*count)
    return result


@torch.no_grad()
def train_seed(root, report, data, val, seed):
    cfg = report['config']
    arms, device = cfg['arms'], cfg['device']
    names = list(arms)
    init = initialize(dict(classes=100, dim=val.x.shape[1]),
                      dict(head_std=cfg['head_std'], tokens=3, prompt_std=0.), seed, device)['fozo_head']
    rows = report['runs'].setdefault(str(seed), [])
    if rows:
        last = rows[-1]
        path = root/last['file']
        if digest(path) != last['sha256']:
            raise ValueError(f'Checkpoint changed: {path}')
        obj = torch.load(path, map_location=device, weights_only=True)
        if (obj['config'] != cfg or obj['names'] != names or obj['seed'] != seed
                or obj['epoch'] != last['epoch'] or last['epoch'] != len(rows)-1
                or last['step'] != last['epoch']*cfg['steps_per_epoch']
                or last['samples'] != last['epoch']*cfg['samples_per_epoch']):
            raise ValueError('Incompatible block experiment checkpoint')
        heads, velocity = obj['heads'], obj['velocity']
        step, samples = last['step'], last['samples']
    else:
        heads = torch.cat((init['weight'], init['bias'][:, None]), 1).repeat(len(arms), 1, 1)
        velocity = torch.zeros_like(heads)
        step = samples = 0
    if len(rows) > cfg['epochs']:
        return
    plan = ProbePlan(arms, heads)
    if not rows:
        report.setdefault('initial_noise', {})[str(seed)] = initial_noise(plan, heads, data, seed, cfg)
    z = heads.new_empty(plan.width, *heads.shape[1:])
    for epoch in range(len(rows), cfg['epochs']+1):
        if epoch:
            extra = torch.Generator(device=device).manual_seed(seed*1000+100+epoch)
            shuffle = torch.Generator(device=device).manual_seed(seed*1000+200+epoch)
            # Preserve the old 64-direction generator's draw size for paired controls.
            batches = mq.direction_batches(data, seed, epoch, step, z[:64], init)
            for step, x, y in batches:
                if len(z) > 64:
                    z[64:].normal_(generator=extra)
                permutation = torch.randperm(heads.size(1), generator=shuffle, device=device)
                plan.update(heads, velocity, z, x, y, permutation, cfg['sigma'])
                samples += len(y)
                if step == 1 or step % 1000 == 0:
                    if not torch.isfinite(heads).all():
                        raise ArithmeticError(f'Nonfinite classifier at seed={seed} step={step}')
                    report['progress'] = dict(seed=seed, epoch=epoch, step=step, samples=samples)
                    write_json(root/'report.json', report)
                    emit('blocks_progress', **report['progress'])
        if step != epoch*cfg['steps_per_epoch'] or samples != epoch*cfg['samples_per_epoch']:
            raise ValueError('Unexpected step or sample count')
        scores = evaluate(heads, arms, val, step)
        path = root/f'{seed}-epoch-{epoch}.pt'
        save(path, dict(config=cfg, seed=seed, names=names, epoch=epoch,
                        heads=heads.cpu(), velocity=velocity.cpu()))
        rows.append(dict(epoch=epoch, step=step, samples=samples, scores=scores,
                         file=path.name, sha256=digest(path)))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('blocks_epoch', seed=seed, epoch=epoch, step=step,
             top1={k: v['top1'] for k, v in scores.items()})


def show(report):
    cfg = report['config']
    print('CIFAR-100 blocks |', report['status'], '| 种子', cfg['seeds'], '| 新增骨干前向 0')
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    runs = []
    for seed in cfg['seeds']:
        rows = report['runs'].get(str(seed), [])
        if rows:
            runs.append(rows)
            print(seed, '已保存轮次', rows[-1]['epoch'], '| 步数', rows[-1]['step'])
    if not runs:
        return
    epoch = min(len(rows) for rows in runs)-1
    print(f'已启动的 {len(runs)} 个种子共同完成第 {epoch} 轮 | 每组每种子累计计数')
    noise = [s for key, s in report['initial_noise'].items() if report['runs'].get(key)]
    variances = {name: statistics.mean(s[name]['variance'] for s in noise) for name in cfg['arms']}
    print(f"初始估计方差 | 每种子 {cfg['noise_batches']} 批，每批两次独立估计，诊断开销另计")
    print('逐轮 Top-1 含初始 | 末轮均值 ± 样本标准差 | 组间差按相同优化器和查询数配对')
    for name, arm in cfg['arms'].items():
        curve = [statistics.mean(rows[i]['scores'][name]['top1'] for rows in runs)
                 for i in range(epoch+1)]
        metrics = [rows[epoch]['scores'][name] for rows in runs]
        sd = f" ± {statistics.stdev(m['top1'] for m in metrics):.2%}" if len(runs) > 1 else ''
        ce = statistics.mean(m['loss'] for m in metrics)
        line = (f"{name:13s} " + ' '.join(f'{v:.2%}' for v in curve) + sd
                + f" | CE {ce:.6f} | 批损失查询 {metrics[0]['loss_queries']}"
                + f" | 中心/扰动投影 {metrics[0]['center_projections']}/{metrics[0]['direction_projections']}")
        line += f" | 初始方差 {variances[name]:.4g}"
        if arm['groups'] > 1:
            dense = name.replace('_block', '_dense')
            if dense != name and dense in cfg['arms']:
                delta = [100*(m['top1']-r[epoch]['scores'][dense]['top1']) for m, r in zip(metrics, runs)]
                line += f' | 较整头 {statistics.mean(delta):+.3f} pp {[round(d, 2) for d in delta]}'
                if variances[dense] > 0:
                    line += f' | 方差比 {variances[name]/variances[dense]:.3f}'
            else:
                line += ' | 高查询预算，无同预算对照'
        print(line)


def panel(root, cfg, data):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = dict(config=cfg, runs={})
        if path.exists():
            report = json.loads(path.read_text())
            if report['config'] != cfg:
                raise ValueError('Feature cache or block experiment settings changed')
            if report['status'] in ('completed', 'smoke_only'):
                return show(report)
        report['status'] = 'running'
        report.pop('error', None)
        report.pop('progress', None)
        write_json(path, report)
        val = Cached(data['val'].x.to(cfg['device']), data['val'].y.to(cfg['device']))
        try:
            for seed in cfg['seeds']:
                train_seed(root, report, data, val, seed)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          error=repr(exc))
            write_json(path, report)
            raise
        report['status'] = 'smoke_only' if cfg['smoke'] else 'completed'
        write_json(path, report)
        show(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['blocks', 'blocks-smoke', 'blocks-status'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    smoke = args.stage == 'blocks-smoke'
    root = args.output/('blocks-smoke-v1' if smoke else 'blocks-v1')
    if args.stage == 'blocks-status':
        path = root/'report.json'
        if not path.exists():
            print('未找到正式报告', path)
            return
        return show(json.loads(path.read_text()))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data, source = mq.load_cache(args.output/'diagnose-v1', smoke)
    sizes = [len(data[k]) for k in SPLITS[:-1]]
    cfg = dict(format='g2_cifar100_blocks_v1', **source, device=args.device, smoke=smoke,
               seeds=list(SEEDS[:1] if smoke else SEEDS), epochs=1 if smoke else 5,
               head_std=.001, batch_size=BS, arms=experiments(), sigma=mq.SIGMA,
               noise_batches=2 if smoke else 32,
               official_test_read=False, backbone_calls=0, samples_per_epoch=sum(sizes),
               steps_per_epoch=sum(math.ceil(n/BS) for n in sizes))
    panel(root, cfg, data)


if __name__ == '__main__':
    main()
