"""Paired CIFAR-100 rate controls, then a shared 5/10/20-epoch budget study."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from . import g2_cifar100_multiq as mq
from . import g2_cifar100_optim as opt
from .calibrate import emit
from .data import digest
from .g2_cifar100_diagnose import BS, Cached, SPLITS
from .g2_fozo import SEEDS, initialize, score

# (nominal learning rate, classical momentum). The 64-direction B arm is G.
RATES = {'A': (1e-4, 0.), 'B': (1e-4, .9), 'C': (1e-3, 0.),
         'D': (1e-5, .9), 'E': (3e-4, .9), 'F': (1e-3, .9)}
SCREEN = [k+'32' for k in RATES] + ['B64']
WIDTHS = (16, 32, 64)


def read_prior(output, cfg):
    reports = {}
    for subdir, fmt in [('multiq-v1', 'g2_cifar100_multiq_v1'), ('optim-v1', 'g2_cifar100_optim_v1')]:
        path = output/subdir/'report.json'
        report = json.loads(path.read_text())
        expected = {k: cfg[k] for k in ('device', 'meta', 'features', 'batch_size', 'seeds',
                                         'head_std', 'sigma', 'official_test_read')}
        expected.update(format=fmt, smoke=False, epochs=5, lr=1e-4)
        if subdir == 'optim-v1':
            expected.update(momentum=.9, arms=opt.ARMS, reference_sha256=cfg['inputs']['multiq-v1'])
        if report['status'] != 'completed' or any(report['config'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'Expected a matching completed {path}')
        reports[subdir] = report
    return reports


def checkpoint(root, cfg, seed, epoch, keys, heads, velocities, phase):
    path = root/f'{phase}-{seed}-{epoch}.pt'
    save(path, dict(config=cfg, seed=seed, epoch=epoch, keys=keys,
                    heads=heads.cpu(), velocities=velocities.cpu()))
    return dict(file=path.name, sha256=digest(path))


def import_seed(output, root, reports, cfg, seed):
    """Merge the two layouts, preserving the *unscaled* PyTorch momentum buffer."""
    runs, heads, velocities = {}, [], []
    for source, report in reports.items():
        rows = report['runs'][str(seed)]
        last = rows[-1]
        path = output/source/last['file']
        if ([r['epoch'] for r in rows] != list(range(6)) or digest(path) != last['sha256']
                or any(r['step'] != i*cfg['steps_per_epoch'] or r['samples'] != i*cfg['samples_per_epoch']
                       for i, r in enumerate(rows))):
            raise ValueError(f'Invalid training history or checkpoint: {path}')
        obj = torch.load(path, weights_only=True, map_location='cpu')
        if obj['config'] != report['config'] or obj['seed'] != seed or obj['epoch'] != 5:
            raise ValueError(f'Incompatible source: {path}')
        if source == 'multiq-v1':
            if max(obj['qs']) != 64:
                raise ValueError('Expected the paired 64-direction stream')
            names = [str(q) for q in obj['qs']]
            mapping = {str(q): f'A{q}' for q in WIDTHS}
        else:
            names = obj['arms']
            if names[:2] != ['momentum16', 'momentum32']:
                raise ValueError('Unexpected order of momentum buffers')
            mapping = {'momentum16': 'B16', 'momentum32': 'B32',
                       'sgd16': 'A16', 'sgd32': 'A32'}
        for i, name in enumerate(names):
            if name not in mapping:
                continue
            key = mapping[name]
            if key in runs:
                raise ValueError(f'Duplicate baseline {key}')
            head = obj['heads'][i]
            heads.append(head)
            velocities.append(obj['state'][0][i] if key.startswith('B') else torch.zeros_like(head))
            runs[key] = [dict(epoch=r['epoch'], step=r['step'], samples=r['samples'],
                              **{k: r['scores'][name][k] for k in ('correct', 'top1', 'loss', 'loss_queries')})
                         for r in rows[1:]]
    if set(runs) != {'A16', 'A32', 'A64', 'B16', 'B32'}:
        raise ValueError('Missing five-epoch controls')
    ref = checkpoint(root, cfg, seed, 5, list(runs), torch.stack(heads), torch.stack(velocities), 'prior')
    for rows in runs.values():
        rows[-1].update(ref)
    return runs


def restore(root, cfg, seed, runs, keys, epoch):
    states, files = [], {}
    for key in keys:
        row = runs[key][-1]
        path = root/row['file']
        if path not in files:
            if digest(path) != row['sha256']:
                raise ValueError(f'Checkpoint changed: {path}')
            files[path] = torch.load(path, map_location=cfg['device'], weights_only=True)
        obj = files[path]
        if obj['config'] != cfg or obj['seed'] != seed or obj['epoch'] != epoch:
            raise ValueError(f'Checkpoint mismatch: {path}')
        i = obj['keys'].index(key)
        states.append((obj['heads'][i], obj['velocities'][i]))
    return tuple(torch.stack(v) for v in zip(*states))


def select(runs):
    def rank(letter):
        final = [seed[letter+'32'][4] for seed in runs.values()]
        return -sum(r['correct'] for r in final), statistics.mean(r['loss'] for r in final)
    return min(RATES, key=rank)


@torch.no_grad()
def advance(root, report, data, val, seed, requested, target, phase):
    cfg = report['config']
    device = cfg['device']
    runs = report['runs'][str(seed)]
    spec = dict(classes=100, dim=val.x.shape[1])
    init = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), seed, device)['fozo_head']
    # Fill any missing prefix first, then share the random directions across widths.
    while True:
        epochs = {k: len(runs.get(k, [])) for k in requested}
        start = min(epochs.values())
        if start >= target:
            return
        keys = [k for k, e in epochs.items() if e == start]
        stop = min([target] + [e for e in epochs.values() if e > start])
        if start:
            heads, velocities = restore(root, cfg, seed, runs, keys, start)
        else:
            heads = torch.cat((init['weight'], init['bias'][:, None]), 1).repeat(len(keys), 1, 1)
            velocities = torch.zeros_like(heads)
        widths = [int(k[1:]) for k in keys]
        plan = mq.pairs(widths, device)
        z = heads.new_empty(64, *heads.shape[1:])
        rates = [RATES[k[0]] for k in keys]
        beta = heads.new_tensor([b for _, b in rates]).view(-1, 1, 1)
        updates = list(zip(heads.unbind(), velocities.unbind(), rates))
        step, samples = start*cfg['steps_per_epoch'], start*cfg['samples_per_epoch']
        for epoch in range(start+1, stop+1):
            for step, x, y in mq.direction_batches(data, seed, epoch, step, z, init):
                samples += len(y)
                coeff = mq.slopes(heads, z, x, y, plan)
                velocities.mul_(beta).add_((coeff @ z.flatten(1)).view_as(heads))
                for head, velocity, (lr, _) in updates:
                    head.add_(velocity, alpha=-lr)
                if step == 1 or step % 1000 == 0:
                    if not torch.isfinite(heads).all():
                        raise ArithmeticError(f'Nonfinite classifier at seed {seed}, step {step}')
                    report['progress'] = dict(phase=phase, seed=seed, epoch=epoch, step=step, arms=keys)
                    write_json(root/'report.json', report)
                    emit('lr_length_progress', **report['progress'])
            if step != epoch*cfg['steps_per_epoch'] or samples != epoch*cfg['samples_per_epoch']:
                raise ValueError('Training sample/step mismatch')
            scores = [score(mq.unpack(h), val.x, val.y)[0] for h in heads]
            ref = checkpoint(root, cfg, seed, epoch, keys, heads, velocities, phase)
            for k, q, metrics in zip(keys, widths, scores):
                runs.setdefault(k, []).append(dict(epoch=epoch, step=step, samples=samples,
                    loss_queries=2*q*step, correct=metrics['correct'], top1=metrics['top1'],
                    loss=metrics['loss'], **ref))
            report.pop('progress', None)
            write_json(root/'report.json', report)
            emit('lr_length_epoch', phase=phase, seed=seed, epoch=epoch, step=step,
                 top1={k: v['top1'] for k, v in zip(keys, scores)})


def summary(report, key, epoch):
    runs = report['runs']
    records = [runs.get(str(s), {}).get(key, []) for s in report['config']['seeds']]
    if any(len(rows) < epoch for rows in records):
        return None
    rows = [r[epoch-1] for r in records]
    values = [r['top1'] for r in rows]
    return dict(values=values, top1=statistics.mean(values), loss=statistics.mean(r['loss'] for r in rows),
                queries=rows[0]['loss_queries'])


def show(report):
    cfg = report['config']
    print('CIFAR-100 lr-length', report['status'], '| 种子', cfg['seeds'], '| 新增骨干前向 0')
    for k in ('progress', 'error'):
        if k in report:
            print(k, report[k])
    for seed, runs in report['runs'].items():
        print(seed, '已保存轮次', {k: len(v) for k, v in runs.items()})

    def display(key, epoch, row):
        values = row['values']
        sd = f' ± {statistics.stdev(values):.2%}' if len(values) > 1 else ''
        lr, beta = RATES[key[0]]
        label = 'G' if key == 'B64' else key[0]
        print(f"{label} q={key[1:]} lr={lr:g} β={beta:g} | {epoch} 轮 | 每种子查询 {row['queries']} | "
              f"Top-1 {row['top1']:.2%}{sd} CE {row['loss']:.6f}")

    print('第一阶段 | 第 5 轮')
    results = {k: summary(report, k, 5) for k in SCREEN}
    for key, row in results.items():
        if row:
            display(key, 5, row)
    for left, right in [('D32', 'A32'), ('B32', 'C32'), ('B32', 'A32')]:
        if results[left] and results[right]:
            gains = [100*(a-b) for a, b in zip(results[left]['values'], results[right]['values'])]
            print(f"{left} - {right} | {statistics.mean(gains):+.3f} pp", [round(v, 2) for v in gains])
    if not report.get('selected'):
        return
    chosen = report['selected']
    print('第二阶段 | 选中', chosen, '| 固定优化器与学习率')
    hits = []
    for q in WIDTHS:
        key = f'{chosen}{q}'
        for epoch in range(1, 21):
            row = summary(report, key, epoch)
            if not row:
                break
            if epoch in (5, 10, 20):
                display(key, epoch, row)
            if row['top1'] >= .80:
                hits.append((row['queries'], q, epoch, row['top1']))
    if report['status'] == 'completed':
        equal = [(q, 320//q, summary(report, chosen+str(q), 320//q)) for q in WIDTHS]
        print('等查询对照', equal[0][2]['queries'],
              ' | '.join(f"q={q} × {e}轮 {row['top1']:.2%}" for q, e, row in equal))
        if hits:
            n, q, epoch, acc = min(hits)
            print(f'平均达到 80% 的最低观测查询量 {n} | q={q} | 第 {epoch} 轮 | Top-1 {acc:.2%}')
        else:
            print('逐轮三种子平均 Top-1 未达到 80%')


def panel(root, cfg, data, prior=None):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('Inputs or settings changed since the last run')
        if report['status'] in ('smoke_only', 'completed'):
            return show(report)
    else:
        runs = {str(s): {} if cfg['smoke'] else import_seed(root.parent, root, prior, cfg, s)
                for s in cfg['seeds']}
        report = dict(config=cfg, runs=runs)
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)
    val = Cached(data['val'].x.to(cfg['device']), data['val'].y.to(cfg['device']))
    try:
        for seed in cfg['seeds']:
            advance(root, report, data, val, seed, SCREEN, 5, 'rates')
        chosen = select(report['runs'])
        report['selected'] = chosen
        write_json(path, report)
        emit('selected_rate', arm=chosen, lr=RATES[chosen][0], momentum=RATES[chosen][1])
        show(report)
        for target in (5, 10, 20):
            for seed in cfg['seeds']:
                advance(root, report, data, val, seed, [chosen+str(q) for q in WIDTHS], target, 'length')
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report.pop('progress', None)
    report['status'] = 'smoke_only' if cfg['smoke'] else 'completed'
    write_json(path, report)
    show(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['lr-length', 'lr-length-smoke', 'lr-length-status'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    smoke = args.stage == 'lr-length-smoke'
    root = args.output/('lr-length-smoke-v1' if smoke else 'lr-length-v1')
    if args.stage == 'lr-length-status':
        path = root/'report.json'
        if not path.exists():
            print('未找到正式报告', path)
            return
        return show(json.loads(path.read_text()))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data, source = mq.load_cache(args.output/'diagnose-v1', smoke)
    sizes = [len(data[k]) for k in SPLITS[:-1]]
    cfg = dict(format='g2_cifar100_lr_length_v1', **source, device=args.device, smoke=smoke,
               seeds=list(SEEDS[:1] if smoke else SEEDS), head_std=.001, batch_size=BS,
               sigma=mq.SIGMA, rates={k: list(v) for k, v in RATES.items()}, official_test_read=False,
               steps_per_epoch=sum(math.ceil(n/BS) for n in sizes), samples_per_epoch=sum(sizes),
               inputs={} if smoke else {d: digest(args.output/d/'report.json') for d in ('multiq-v1','optim-v1')})
    panel(root, cfg, data, None if smoke else read_prior(args.output, cfg))


if __name__ == '__main__':
    main()
