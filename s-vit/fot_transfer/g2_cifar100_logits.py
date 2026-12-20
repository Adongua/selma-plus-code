"""Plaintext per-example logit differences and exact linear-head controls on cached G2 features."""
import argparse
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
from .g2_cifar100_diagnose import BS, SPLITS
from .g2_fozo import SEEDS, initialize, score

QS = (1, 4, 8, 16, 32, 64)
ZO_NAMES = tuple(f'zo{q}' for q in QS)
NAMES = ZO_NAMES + ('exact_sgd', 'exact_adam')
ADAM_FORMAT = 'g2_cifar100_logits_adam_v1'
LR, ADAM_LR, SIGMA = .003, .001, .001


def reference(path, cfg):
    """Read A from the length study without importing its parameters."""
    prior = json.loads(path.read_text())
    c = prior['config']
    fields = ('meta', 'features', 'seeds', 'head_std', 'batch_size', 'steps_per_epoch',
              'samples_per_epoch', 'official_test_read', 'sigma', 'smoke')
    if (prior['status'] != 'completed' or c['format'] != 'g2_cifar100_lr_length_v1'
            or c['rates']['E'] != [.0003, .9] or any(c[k] != cfg[k] for k in fields)):
        raise ValueError(f'Expected matching completed lr-length experiment: {path}')
    rows = {}
    for seed in cfg['seeds']:
        run = prior['runs'][str(seed)]['E64']
        if len(run) != 20:
            raise ValueError('Incomplete E64 reference')
        for epoch in (5, 20):
            r = run[epoch-1]
            steps = cfg['steps_per_epoch']*epoch
            if (r['epoch'], r['step'], r['loss_queries']) != (epoch, steps, 128*steps):
                raise ValueError('Unexpected E64 budget')
            rows.setdefault(str(epoch), []).append(r['top1'])
    return rows


def sgd_reference(path, expected):
    """Read matched validation metrics only. Never warm-start from a trained SGD head."""
    prior = json.loads(path.read_text())
    if prior['status'] != 'completed' or prior['config'] != expected:
        raise ValueError(f'Expected completed logits-v1 with matching features, device and settings: {path}')
    controls = {}
    for seed in expected['seeds']:
        rows = prior['runs'][str(seed)]
        if len(rows) != expected['epochs']+1:
            raise ValueError(f'Incomplete logits-v1 history for {seed}')
        for epoch, row in enumerate(rows):
            steps = epoch * expected['steps_per_epoch']
            if (row['epoch'], row['step'], row['samples']) != (epoch, steps, epoch*expected['samples_per_epoch']):
                raise ValueError(f'Unexpected logits-v1 step count for {seed}')
            for name, q in zip(NAMES, (*QS, 0, 0)):
                s = row['scores'][name]
                if (s['head_forwards'], s['local_loss_queries']) != (steps, 2*q*steps):
                    raise ValueError(f'Unexpected logits-v1 query count for {seed} {name}')
        controls[str(seed)] = [row['scores'] for row in rows]
    return controls


def plan(device):
    # Reuse the same q-prefix for every arm. A fixed reduction avoids CUDA atomic sums.
    arm, direction, counts = mq.pairs(QS, device)
    average = (torch.arange(len(QS), device=device)[:, None] == arm).float()/counts
    return arm, direction, average


def logit_slopes(logits, y, directions, layout):
    """One independent Gaussian per (direction, example). Keep per-example losses."""
    arm, direction, average = layout
    u = directions.index_select(0, direction)
    base = logits.index_select(0, arm).double()
    shift = u.double()*SIGMA
    pair = torch.stack((base+shift, base-shift))
    ce = F.cross_entropy(pair.flatten(0, 2), y.repeat(2*len(arm)), reduction='none')
    plus, minus = ce.view(2, len(arm), len(y))
    slopes = ((plus-minus)/(2*SIGMA)).to(u.dtype)
    per_direction = slopes.unsqueeze(-1)*u
    return (average.to(u.dtype) @ per_direction.flatten(1)).view_as(logits)


def exact_slopes(logits, y):
    prob = logits.softmax(-1)
    index = y[None, :, None].expand(len(logits), -1, 1)
    return prob.scatter_add_(2, index, prob.new_full(index.shape, -1.))


def gradients(heads, x, y, directions, layout):
    # x includes a trailing one, so this also updates the bias.
    logits = F.linear(x, heads.flatten(0, 1)).view(len(x), *heads.shape[:2]).transpose(0, 1)
    slopes = logit_slopes(logits[:len(QS)], y, directions, layout)
    if len(heads) == len(NAMES):
        slopes = torch.cat((slopes, exact_slopes(logits[len(QS):], y)))
    return slopes.transpose(1, 2) @ x / len(y)


def measure(heads, val, step):
    scores = {}
    for name, h, q in zip(NAMES, heads, (*QS, 0, 0)):
        metrics, _ = score(mq.unpack(h), val.x, val.y)
        scores[name] = dict(**metrics, head_forwards=step, local_loss_queries=2*q*step)
    return scores


@torch.no_grad()
def train_seed(root, report, data, val, seed):
    cfg = report['config']
    device = cfg['device']
    zo_adam = cfg.get('format') == ADAM_FORMAT
    names = ZO_NAMES if zo_adam else NAMES
    rows = report['runs'].setdefault(str(seed), [])
    step = samples = 0
    if rows:
        row = rows[-1]
        path = root/row['file']
        if digest(path) != row['sha256']:
            raise ValueError(f'Checkpoint changed: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['seed'] != seed or state['epoch'] != len(rows)-1
                or row['epoch'] != state['epoch']):
            raise ValueError('Incompatible checkpoint')
        heads = state['heads'].to(device)
        step, samples = row['step'], row['samples']
    else:
        spec = dict(dim=val.x.shape[1], classes=100)
        init = initialize(spec, dict(head_std=cfg['head_std'], tokens=3, prompt_std=0.),
                          seed, device)['fozo_head']
        heads = torch.cat((init['weight'], init['bias'][:, None]), 1).repeat(len(names), 1, 1)
    # Adam is elementwise and all q arms take one step per batch.
    adam_head = heads if zo_adam else heads[-1]
    adam = torch.optim.Adam([adam_head], lr=ADAM_LR)
    if rows:
        adam.load_state_dict(state['adam'])
    layout = plan(device)
    for epoch in range(len(rows), cfg['epochs']+1):
        if epoch:
            gen = torch.Generator(device=device).manual_seed(seed*1000+epoch)
            for _, x, y in epoch_batches(data, epoch, BS, seed):
                x, y = x.to(device), y.to(device)
                u = torch.randn(max(QS), len(y), heads.shape[1], device=device, generator=gen)
                grad = gradients(heads, x, y, u, layout)
                if zo_adam:
                    adam_head.grad = grad
                else:
                    heads[:-1].add_(grad[:-1], alpha=-LR)
                    adam_head.grad = grad[-1]
                adam.step()
                step += 1
                samples += len(y)
                if step == 1 or step % 1000 == 0:
                    if not torch.isfinite(heads).all():
                        raise ArithmeticError(f'Nonfinite classifier at seed {seed}, step {step}')
                    report['progress'] = dict(seed=seed, epoch=epoch, step=step, samples=samples)
                    write_json(root/'report.json', report)
                    emit('logits_progress', **report['progress'])
        if step != epoch*cfg['steps_per_epoch'] or samples != epoch*cfg['samples_per_epoch']:
            raise ValueError('Training sample/step mismatch')
        scores = measure(heads, val, step)
        if zo_adam and not cfg['smoke'] and epoch == 0:
            old = report['reference'][str(seed)][0]
            if any(scores[k]['correct'] != old[k]['correct'] or
                   abs(scores[k]['loss']-old[k]['loss']) > 1e-5 for k in names):
                raise ValueError(f'Initial classifier differs from logits-v1 for seed {seed}')
        path = root/f'{seed}-epoch-{epoch}.pt'
        save(path, dict(config=cfg, seed=seed, epoch=epoch, heads=heads.cpu(), adam=adam.state_dict()))
        rows.append(dict(epoch=epoch, step=step, samples=samples, scores=scores,
                         file=path.name, sha256=digest(path)))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('logits_epoch', seed=seed, epoch=epoch, step=step,
             top1={k: v['top1'] for k, v in scores.items()})


def compare_adam(report, runs, n):
    cfg = report['config']
    scores = [run[n-1]['scores'] for run in runs]
    print(f'第 {n-1} 轮 | 每组每种子分类头批前向 {runs[0][n-1]["step"]} | 配对差按种子顺序，单位 pp')
    controls = [report['reference'][str(seed)][n-1] for seed in cfg['seeds']] if not cfg['smoke'] else []
    if controls:
        for key in ('exact_sgd', 'exact_adam'):
            print(f"{key} Top-1 {statistics.mean(s[key]['top1'] for s in controls):.2%} "
                  f"CE {statistics.mean(s[key]['loss'] for s in controls):.6f}")
    final = {}
    for q, name in zip(QS, ZO_NAMES):
        values = [s[name]['top1'] for s in scores]
        final[q] = statistics.mean(values)
        sd = f' ± {statistics.stdev(values):.2%}' if len(values) > 1 else ''
        ce = statistics.mean(s[name]['loss'] for s in scores)
        line = (f"Adam q={q:2d} 本地差分批查询 {scores[0][name]['local_loss_queries']} | "
                f"Top-1 {final[q]:.2%}{sd} CE {ce:.6f}")
        if controls:
            for key, label in ((name, '同 q SGD'), ('exact_adam', '精确 Adam')):
                delta = [100*(v-c[key]['top1']) for v, c in zip(values, controls)]
                line += f' | 较{label} {statistics.mean(delta):+.3f} pp {[round(d, 2) for d in delta]}'
        print(line)
    if report['status'] == 'completed':
        for target in (.80, .82, .84):
            hits = [q for q in QS if final[q] >= target]
            print(f'末轮平均达到 {target:.0%} 的最小已测 q', min(hits) if hits else '未达到')


def show(report):
    cfg = report['config']
    zo_adam = cfg.get('format') == ADAM_FORMAT
    print('CIFAR-100', 'logits-adam' if zo_adam else 'logits', report['status'],
          '| 种子', cfg['seeds'], '| 新增骨干前向 0')
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    if not zo_adam:
        for epoch, values in report.get('reference', {}).items():
            print(f'旧 FOZO E64 第 {epoch} 轮 | Top-1 {statistics.mean(values):.2%}')
    runs = [report['runs'].get(str(s), []) for s in cfg['seeds']]
    for seed, rows in zip(cfg['seeds'], runs):
        if rows:
            print(seed, '已保存轮次', rows[-1]['epoch'],
                  ' '.join(f"{k} {v['top1']:.2%}" for k, v in rows[-1]['scores'].items()))
    n = min(map(len, runs))
    if not n:
        return
    print('共同完成轮次的平均 Top-1（含初始）')
    final = {}
    for name in (ZO_NAMES if zo_adam else NAMES):
        curve = [statistics.mean(rows[i]['scores'][name]['top1'] for rows in runs) for i in range(n)]
        print(name, ' '.join(f'{v:.2%}' for v in curve))
        final[name] = curve[-1]
    if zo_adam:
        return compare_adam(report, runs, n)
    print(f'第 {n-1} 轮 | 每组每种子分类头批前向 {runs[0][n-1]["step"]} | 差值按种子顺序，单位 pp')
    for name in NAMES:
        scores = [rows[n-1]['scores'] for rows in runs]
        accs = [s[name]['top1'] for s in scores]
        sd = f' ± {statistics.stdev(accs):.2%}' if len(accs) > 1 else ''
        ce = statistics.mean(s[name]['loss'] for s in scores)
        diff = [round(100*(s[name]['top1']-s['exact_sgd']['top1']), 2) for s in scores]
        queries = scores[0][name]['local_loss_queries']
        print(f'{name:11s} 本地差分批查询 {queries} | Top-1 {final[name]:.2%}{sd} CE {ce:.6f} '
              f'| 较精确 SGD {100*(final[name]-final["exact_sgd"]):+.3f} pp {diff}')
    if report['status'] == 'completed':
        for target in (.75, .8):
            hits = [q for q in QS if final[f'zo{q}'] >= target]
            print(f'末轮平均达到 {target:.0%} 的最小已测 q', min(hits) if hits else '未达到')
        print(f"q=64 较精确 Adam {100*(final['zo64']-final['exact_adam']):+.3f} pp")


def panel(root, cfg, data, baseline):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg or report['reference'] != baseline:
            raise ValueError('Inputs or settings changed since the last run')
        if report['status'] in ('completed', 'smoke_only'):
            return show(report)
    else:
        report = dict(config=cfg, reference=baseline, runs={})
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)
    val = mq.Cached(data['val'].x.to(cfg['device']), data['val'].y.to(cfg['device']))
    try:
        for seed in cfg['seeds']:
            train_seed(root, report, data, val, seed)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report['status'] = 'smoke_only' if cfg['smoke'] else 'completed'
    write_json(path, report)
    show(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[name+suffix for name in ('logits', 'logits-adam')
                                          for suffix in ('', '-smoke', '-status')])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    smoke = args.stage.endswith('-smoke')
    root = args.output/(args.stage.removesuffix('-status')+'-v1')
    if args.stage.endswith('-status'):
        path = root/'report.json'
        if not path.exists():
            print('未找到正式报告', path)
            return
        return show(json.loads(path.read_text()))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data, source = mq.load_cache(args.output/'diagnose-v1', smoke)
    sizes = [len(data[k]) for k in SPLITS[:-1]]
    cfg = dict(format='g2_cifar100_logits_v1', **source, device=args.device, smoke=smoke,
               seeds=list(SEEDS[:1] if smoke else SEEDS), epochs=1 if smoke else 5,
               head_std=.001, batch_size=BS, qs=list(QS), lr=LR, adam_lr=ADAM_LR,
               sigma=SIGMA, official_test_read=False, samples_per_epoch=sum(sizes),
               steps_per_epoch=sum(math.ceil(n/BS) for n in sizes))
    if args.stage.startswith('logits-adam'):
        baseline = {} if smoke else sgd_reference(args.output/'logits-v1'/'report.json', cfg)
        cfg.update(format=ADAM_FORMAT, lr=ADAM_LR, optimizer='Adam', betas=[.9, .999], eps=1e-8)
    else:
        baseline = {} if smoke else reference(args.output/'lr-length-v1'/'report.json', cfg)
    panel(root, cfg, data, baseline)


if __name__ == '__main__':
    main()
