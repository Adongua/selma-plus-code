"""Cached CIFAR-100 linear heads with paired, nested Gaussian FOZO directions."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import CIFAR100_G2_FORMAT
from .calibrate import emit
from .cifar100 import SHA256
from .data import digest
from .epoch_compare import epoch_batches
from .full_zo import Directions
from .g2_cifar100_diagnose import BS, Cached, SPLITS
from .g2_fozo import SEEDS, initialize, score

QS = (1, 4, 8, 16, 32, 64)
TARGET = .70
LR, SIGMA = 1e-4, 1e-3
COUNTS = (13334, 13333, 13333, 5000)


def load_cache(root, smoke):
    report = json.loads((root/'report.json').read_text())
    cfg = report['config']
    meta = cfg['meta']
    if (report['status'] != 'completed' or cfg['format'] != 'cifar100_linear_v1'
            or cfg['smoke'] or cfg['epochs'] != 5 or cfg['batch_size'] != BS
            or cfg['seeds'] != list(SEEDS) or cfg['head_std'] != .001
            or meta['archive_sha256'] != SHA256 or meta['official_test_read']
            or meta['backbone'] != CIFAR100_G2_FORMAT or meta['smoke']):
        raise ValueError('Expected the completed CIFAR-100 G2 diagnosis with the original split')
    data, checksums = {}, {}
    for split, count in zip(SPLITS, COUNTS):
        path = root/f'g2-{split}.pt'
        checksums[split] = digest(path)
        if checksums[split] != report['features']['g2'][split]['sha256']:
            raise ValueError(f'Feature cache checksum mismatch: {path}')
        x, y = torch.load(path, map_location='cpu', weights_only=True)
        if (x.shape != (count, 768) or x.dtype != torch.float32 or not torch.isfinite(x).all()
                or y.shape != (count,) or y.dtype != torch.long or y.min() < 0 or y.max() >= 100):
            raise ValueError(f'Invalid cache: {path}')
        data[split] = Cached(x, y)
    for splits, per_class in ((SPLITS[:-1], 400), (['val'], 50)):
        y = torch.cat([data[k].y for k in splits])
        if not torch.all(torch.bincount(y, minlength=100) == per_class):
            raise ValueError('Unexpected label distribution')
    if smoke:
        for k in SPLITS[:-1]:
            data[k] = Cached(data[k].x[:5], data[k].y[:5])
    # Fold the linear bias into the last feature for the perturbation projection.
    for k in SPLITS[:-1]:
        data[k].x = F.pad(data[k].x, (0, 1), value=1.)
    refs = {}
    if not smoke:
        refs = {arm: [report['runs'][arm][str(s)][-1]['top1'] for s in SEEDS]
                for arm in ('A', 'B')}
        if report.get('reference'):
            refs['C'] = [report['reference']['C'][str(s)]['top1'] for s in SEEDS]
    return data, dict(meta=meta, features=checksums, references=refs)


def pairs(qs, device):
    # Only materialize valid (head, direction) loss queries.
    arm, direction = zip(*[(i, j) for i, q in enumerate(qs) for j in range(q)])
    return (torch.tensor(arm, device=device), torch.tensor(direction, device=device),
            torch.tensor(qs, dtype=torch.float32, device=device)[:, None])


@torch.no_grad()
def slopes(heads, z, x, y, plan):
    """Return signed slopes divided by the number of directions in each arm."""
    arm, direction, counts = plan
    n, classes, _ = heads.shape
    centers = F.linear(x, heads.flatten(0, 1)).view(len(x), n, classes).transpose(0, 1)
    shifts = F.linear(x, z.flatten(0, 1)).view(len(x), len(z), classes).transpose(0, 1)
    base = centers.index_select(0, arm)
    offset = shifts.index_select(0, direction) * SIGMA
    logits = torch.stack((base+offset, base-offset))
    losses = F.cross_entropy(logits.flatten(0, 2), y.repeat(2*len(arm)), reduction='none')
    plus, minus = losses.view(2, len(arm), len(x)).mean(-1)
    coeff = heads.new_zeros(n, len(z))
    coeff[arm, direction] = (plus-minus)/(2*SIGMA)
    return coeff/counts


@torch.no_grad()
def update(heads, z, x, y, plan):
    coeff = slopes(heads, z, x, y, plan)
    heads.flatten(1).addmm_(coeff, z.flatten(1), alpha=-LR)


def direction_batches(data, seed, epoch, step, z, init):
    """Preserve the original Gaussian stream, including the width of each draw."""
    first = Directions('mezo', seed, 1, 1)
    gen = torch.Generator(device=z.device).manual_seed(seed*1000+epoch)
    for _, x, y in epoch_batches(data, epoch, BS, seed):
        step += 1
        original = first.sample(init, step)
        z[0, :, :-1].copy_(original['weight'])
        z[0, :, -1].copy_(original['bias'])
        z[1:].normal_(generator=gen)
        yield step, x.to(z.device), y.to(z.device)


def select(scores):
    candidates = [q for q in QS if q > 1 and scores[q]['top1'] >= TARGET]
    if not candidates:
        candidates = [min(QS[1:], key=lambda q: (-scores[q]['top1'], scores[q]['loss'], q))]
    return [1, *candidates]


def unpack(h):
    return dict(weight=h[:, :-1], bias=h[:, -1])


def measure(heads, qs, val, step):
    if not torch.isfinite(heads).all():
        raise ArithmeticError('Nonfinite classifier')
    result = {}
    for q, h in zip(qs, heads):
        metrics, _ = score(unpack(h), val.x, val.y)
        result[str(q)] = dict(**metrics, loss_queries=2*q*step)
    return result


@torch.no_grad()
def train_seed(root, report, data, seed, qs):
    cfg = report['config']
    device = cfg['device']
    val = Cached(data['val'].x.to(device), data['val'].y.to(device))
    spec = dict(classes=100, dim=val.x.shape[1])
    init = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), seed, device)['fozo_head']
    heads = torch.cat((init['weight'], init['bias'][:, None]), 1).repeat(len(qs), 1, 1)
    rows = report['runs'].setdefault(str(seed), [])
    path = root/'report.json'
    if not rows:
        rows.append(dict(epoch=0, step=0, samples=0, scores=measure(heads, qs, val, 0)))
        write_json(path, report)
    last = rows[-1]
    if last['epoch'] == cfg['epochs']:
        return
    if last['epoch']:
        checkpoint = root/last['file']
        if digest(checkpoint) != last['sha256']:
            raise ValueError('Multi-direction head checkpoint changed')
        obj = torch.load(checkpoint, map_location=device, weights_only=True)
        if (obj['config'] != cfg or obj['seed'] != seed or obj['epoch'] != last['epoch']
                or obj['qs'] != list(qs)):
            raise ValueError('Incompatible multi-direction checkpoint')
        heads = obj['heads']
    step, samples = last['step'], last['samples']
    plan = pairs(qs, device)
    z = heads.new_empty(max(qs), *heads.shape[1:])
    for epoch in range(last['epoch']+1, cfg['epochs']+1):
        # Restartable extra directions. The first direction replays FOZO Head exactly
        # on the same device type. The cached features may differ by FP roundoff.
        for step, x, y in direction_batches(data, seed, epoch, step, z, init):
            samples += len(y)
            update(heads, z, x, y, plan)
            if step == 1 or step % 1000 == 0:
                if not torch.isfinite(heads).all():
                    raise ArithmeticError(f'Nonfinite head at step {step}')
                report['progress'] = dict(seed=seed, epoch=epoch, step=step, qs=list(qs))
                write_json(path, report)
                emit('multiq_progress', **report['progress'])
        metrics = measure(heads, qs, val, step)
        checkpoint = root/f'{seed}-epoch-{epoch}.pt'
        save(checkpoint, dict(config=cfg, seed=seed, epoch=epoch, qs=list(qs), heads=heads.cpu()))
        rows.append(dict(epoch=epoch, step=step, samples=samples, scores=metrics,
                         file=checkpoint.name, sha256=digest(checkpoint)))
        report.pop('progress', None)
        if device == 'cuda':
            report['peak_cuda_bytes'] = max(report.get('peak_cuda_bytes', 0),
                                            torch.cuda.max_memory_allocated())
        write_json(path, report)
        emit('multiq_epoch', seed=seed, epoch=epoch, step=step, samples=samples, scores=metrics)


def show(report):
    cfg = report['config']
    print('CIFAR-100 multiq', report['status'], '| 种子', cfg['seeds'], '| 训练骨干前向 0')
    if 'peak_cuda_bytes' in report:
        print(f"PyTorch 峰值显存 {report['peak_cuda_bytes']/2**20:.1f} MiB")
    for key in ('progress', 'error', 'confirm_qs'):
        if key in report:
            print(key, report[key])
    for key, label in [('A', 'Adam'), ('B', '一阶 SGD'), ('C', '原 FOZO 单头')]:
        if key in cfg['references']:
            print(label, f"{statistics.mean(cfg['references'][key]):.2%}")
    runs = list(report['runs'].values())
    for seed, rows in report['runs'].items():
        print('种子', seed, '已保存', rows[-1]['step'], '步')
    if not runs:
        return
    print('首个种子逐轮验证 Top-1（含初始）')
    for q in QS:
        print(f'q={q:2d}', ' '.join(f"{row['scores'][str(q)]['top1']:.2%}" for row in runs[0]))
    passed = []
    for q in QS:
        done = [rows[-1]['scores'] for rows in runs if rows[-1]['epoch'] == cfg['epochs']
                and str(q) in rows[-1]['scores']]
        if not done:
            continue
        values = [s[str(q)]['top1'] for s in done]
        mean = statistics.mean(values)
        ce = statistics.mean(s[str(q)]['loss'] for s in done)
        spread = f' ± {statistics.stdev(values):.2%}' if len(values) > 1 else ''
        gains = [round(100*(v-s['1']['top1']), 3) for v, s in zip(values, done)]
        print(f"q={q:2d} | {len(values)} 个种子 | 每种子查询 {done[0][str(q)]['loss_queries']} | "
              f"Top-1 {mean:.2%}{spread} | CE {ce:.6f} | 较缓存 q=1 {gains} pp")
        if len(values) == 3 and mean >= TARGET:
            passed.append(q)
    if report['status'] == 'completed':
        print('三种子均值达到 70% 的已确认配置中，最小 q', min(passed) if passed else '无')


def panel(root, data, cfg):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    report = dict(config=cfg, runs={})
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('Cache or settings changed. Use a separate output directory.')
        if report['status'] in ('completed', 'smoke_only'):
            return show(report)
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)
    try:
        first, *rest = cfg['seeds']
        train_seed(root, report, data, first, QS)
        if rest:
            first_scores = report['runs'][str(first)][-1]['scores']
            confirm = select({int(k): v for k, v in first_scores.items()})
            report['confirm_qs'] = confirm
            write_json(path, report)
            emit('multiq_selected', qs=confirm)
            for seed in rest:
                train_seed(root, report, data, seed, confirm)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report['status'] = 'smoke_only' if cfg['smoke'] else 'completed'
    write_json(path, report)
    show(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['multiq', 'multiq-smoke', 'multiq-status'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = p.parse_args()
    smoke = a.stage == 'multiq-smoke'
    root = a.output/('multiq-smoke-v1' if smoke else 'multiq-v1')
    if a.stage == 'multiq-status':
        path = root/'report.json'
        if not path.exists():
            print('未找到正式实验', path)
            return
        return show(json.loads(path.read_text()))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data, source = load_cache(a.output/'diagnose-v1', smoke)
    cfg = dict(format='g2_cifar100_multiq_v1', **source, smoke=smoke, device=a.device,
               seeds=list(SEEDS[:1] if smoke else SEEDS), qs=list(QS), target=TARGET,
               epochs=1 if smoke else 5, batch_size=BS, lr=LR, sigma=SIGMA, head_std=.001,
               backbone_calls=0, official_test_read=False)
    panel(root, data, cfg)


if __name__ == '__main__':
    main()
