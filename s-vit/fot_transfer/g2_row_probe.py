"""Paired floating-point accuracy screen. Reads existing G2 caches, never runs a backbone."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.imagenet_data import write_json
from .data import digest
from .epoch_compare import epoch_batches
from .g2_cifar100_diagnose import BS, Cached, SPLITS
from .g2_cifar100_logits import exact_slopes
from .g2_cifar100_multiq import load_cache, unpack
from .g2_fozo import SEEDS, initialize, score
from .g2_mpc import CONFIG, CLASSES
from .g2_row_adam import PlainRowAdam


def cached(root, dataset):
    path = root/('diagnose-v1' if dataset == 'cifar100' else 'exact-adam-v1')
    r = json.loads((path/'report.json').read_text())
    files = r['features']['g2']
    if dataset == 'cifar100':
        data, refs = load_cache(path, False)
        reference = refs['references']['A']
    else:
        tiny = dataset == 'tiny-imagenet'
        fmt = 'g2_tiny_imagenet_exact_adam_v1' if tiny else 'g2_cifar10_exact_adam_v1'
        cfg = r['config']
        if (r['status'] != 'completed' or cfg['format'] != fmt or cfg['smoke']
                or cfg['epochs'] != 5 or cfg['seeds'] != list(SEEDS) or cfg['batch_size'] != BS
                or cfg['lr'] != CONFIG.lr or cfg['official_test_read'] or cfg['head_std'] != .001):
            raise ValueError('Need matching completed exact-adam-v1 feature cache')
        reference = [r['runs'][str(s)][-1]['top1'] for s in SEEDS]
        data = {}
        sizes = (26667, 26667, 26666, 10000) if tiny else (13334, 13333, 13333, 5000)
        for k, n in zip(SPLITS, sizes):
            f = path/f'g2-{k}.pt'
            if digest(f) != files[k]['sha256']:
                raise ValueError(f'Cache checksum mismatch: {f}')
            x, y = torch.load(f, weights_only=True, map_location='cpu')
            if (x.shape != (n, 768) or x.dtype != torch.float32 or not torch.isfinite(x).all()
                    or y.shape != (n,) or y.dtype != torch.long or y.min() < 0 or y.max() >= CLASSES[dataset]):
                raise ValueError(f'Unexpected cached tensor: {k}')
            data[k] = Cached(x if k == 'val' else F.pad(x, (0, 1), value=1.), y)
    return data, files, reference


@torch.no_grad()
def train(data, classes, device, seed, epochs, record):
    spec = dict(dim=data['val'].x.shape[1], classes=classes)
    h = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), seed, device)['fozo_head']
    coord = torch.cat((h['weight'], h['bias'][:, None]), 1)
    row = coord.clone()
    adam = torch.optim.Adam([coord], lr=CONFIG.lr, eps=CONFIG.epsilon, betas=(CONFIG.beta1, CONFIG.beta2))
    row_adam = PlainRowAdam(CONFIG)
    vx, vy = data['val'].x.to(device), data['val'].y.to(device)
    steps = samples = 0
    for epoch in range(epochs+1):
        if epoch:
            for _, x, y in epoch_batches(data, epoch, BS, seed):
                x, y = x.to(device), y.to(device)
                grad = exact_slopes(torch.stack([x@coord.T, x@row.T]), y).transpose(1, 2) @ x / len(y)
                coord.grad = grad[0]
                adam.step()
                row = row_adam.update(row, grad[1])
                steps += 1
                samples += len(y)
        record(dict(epoch=epoch, steps=steps, samples=samples,
                    coordinate=score(unpack(coord), vx, vy)[0], row=score(unpack(row), vx, vy)[0]))


def summary(r):
    lines = [f"{r['dataset']} | {r['status']} | BS={BS} | ε={r['epsilon']} | 新增骨干前向 0",
             f"原逐坐标 Adam ε=1e-8 第 5 轮 {statistics.mean(r['original']):.2%}"]
    for k, f in r['features'].items():
        lines.append(f"{k} | 缓存范围记录 {f['ranges']['failures']}")
    for seed, rows in r['runs'].items():
        lines.append(f"{seed} 已完成 {len(rows)-1} 轮")
    for runs in zip(*(r['runs'].get(str(s), []) for s in r['seeds'])):
        def fmt(key):
            vals = [v[key]['top1'] for v in runs]
            std = f' ± {statistics.stdev(vals):.2%}' if len(vals)>1 else ''
            return f"{statistics.mean(vals):.2%}{std} CE {statistics.mean(v[key]['loss'] for v in runs):.6f}"
        diff = [100*(v['row']['top1']-v['coordinate']['top1']) for v in runs]
        lines.append(f"第 {runs[0]['epoch']} 轮 | 逐坐标 {fmt('coordinate')} | 按行 {fmt('row')} | "
                     f"配对差 {statistics.mean(diff):+.3f} pp {[round(d, 3) for d in diff]}")
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=CLASSES)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--status', action='store_true')
    p.add_argument('--pilot', action='store_true', help='one seed for two epochs')
    a = p.parse_args()
    path = a.root/('row-pilot-v1' if a.pilot else 'row-adam-v1')/'report.json'
    if a.status:
        if not path.exists():
            raise SystemExit(f'No report yet: {path}')
        print(summary(json.loads(path.read_text())))
        return
    torch.set_float32_matmul_precision('highest')
    data, files, original = cached(a.root, a.dataset)
    seeds = list(SEEDS[:1] if a.pilot else SEEDS)
    r = dict(dataset=a.dataset, status='running', seeds=seeds, features=files,
             epsilon=CONFIG.epsilon, lr=CONFIG.lr, device=a.device, original=original,
             epochs=2 if a.pilot else 5, runs={})
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != r[k] for k in r if k not in ('status', 'runs')):
            raise ValueError('Incompatible row Adam report')
        r = saved
    for seed in seeds:
        key = str(seed)
        if len(r['runs'].get(key, [])) == r['epochs']+1:
            continue
        r['runs'][key] = []  # Replay only a partially completed seed.
        def record(row):
            r['runs'][key].append(row)
            write_json(path, r)
            print(seed, row, flush=True)
        train(data, CLASSES[a.dataset], a.device, seed, r['epochs'], record)
    r['status'] = 'pilot_only' if a.pilot else 'completed'
    write_json(path, r)
    print(summary(r))


if __name__ == '__main__':
    main()
