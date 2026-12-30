"""Paired plaintext linear probes on frozen G2 and ImageNet-21K features."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps
from .calibrate import emit
from .data import digest
from .epoch_compare import epoch_batches
from .g2_cifar import prepare
from .g2_fozo import SEEDS, encode, initialize, score
from .vit21k_probe import CHECKPOINT_SHA256, load_vit

SPLITS = ('party-0', 'party-1', 'party-2', 'val')
ARMS = {'A': ('g2', 'Adam', .001), 'B': ('g2', 'SGD', .0001), 'E': ('original', 'Adam', .001)}
BS = 4


class Cached:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def sample(self, i):
        return self.x[i], int(self.y[i])


@torch.no_grad()
def extract(data, spec, params, original, args, split, progress):
    ops = StudentOps(params, audit=True) if original is None else None
    features, labels = [], []
    count = 0
    for x, y in data.chunks(args.eval_batch):
        x = x.to(args.device)
        if ops is None:
            tokens, _ = original.transformer(x)
            cls = tokens[:, 0]
        else:
            cls = encode(spec, ops, x)
        features.append(cls.contiguous().cpu())
        labels.append(y)
        count += len(y)
        if count == len(data) or count // 1024 != (count-len(y)) // 1024:
            progress(split=split, samples=count, total=len(data))
    x, y = torch.cat(features), torch.cat(labels)
    if x.shape != (len(data), spec['dim']) or not torch.isfinite(x).all():
        raise ArithmeticError(f'Invalid CLS features for {split}')
    return x, y, ops.report() if ops else None


def cached_data(root, report, data, spec, params, source, args, progress):
    files = report['features'].setdefault(source, {})
    result = {}
    original = None
    if source in ('g2', 'vitlite') and not all(k in files for k in SPLITS):
        params = {k: v.to(args.device, dtype=torch.float32) for k, v in params.items()
                  if not k.startswith('head.')}
    for split in SPLITS:
        path = root / f'{source}-{split}.pt'
        if split in files:
            if digest(path) != files[split]['sha256']:
                raise ValueError(f'Feature cache changed: {path}')
            x, y = torch.load(path, weights_only=True, map_location='cpu')
        else:
            if source == 'original' and original is None:
                original = load_vit(args.checkpoint, args.device, num_classes=spec['classes'])
            x, y, ranges = extract(data[split], spec, params, original, args, split, progress)
            save(path, (x, y))
            files[split] = dict(sha256=digest(path), samples=len(y), ranges=ranges,
                                mean_cls_norm=float(x.norm(dim=1).mean()))
            write_json(root/'report.json', report)
        expected = torch.as_tensor(data[split].labels[list(data[split].indices)])
        if not torch.equal(y, expected) or x.shape != (len(expected), spec['dim']):
            raise ValueError(f'Feature split mismatch: {path}')
        result[split] = Cached(x, y)
    return result


def fit(data, spec, arm, seed, epochs, progress):
    _, method, lr = ARMS[arm]
    # Use exactly the random head and per-owner epoch permutation from FOZO.
    cfg = dict(head_std=.001, tokens=3, prompt_std=0.)
    head = initialize(spec, cfg, seed, 'cpu')['fozo_head']
    for v in head.values():
        v.requires_grad_(True)
    optimizer = getattr(torch.optim, method)(head.values(), lr=lr)
    val = data['val']
    steps = samples = 0
    rows = []
    for epoch in range(epochs + 1):
        if epoch:
            for _, x, y in epoch_batches(data, epoch, BS, seed):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(F.linear(x, head['weight'], head['bias']), y)
                loss.backward()
                optimizer.step()
                steps += 1
                samples += len(y)
        with torch.no_grad():
            metrics, _ = score(head, val.x, val.y)
        row = dict(epoch=epoch, step=steps, train_samples=samples, **metrics)
        rows.append(row)
        progress(**row)
    return rows


def reference(path, cfg):
    """Only compare with a complete matching random-head FOZO experiment."""
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    c = report['config']
    expected = dict(format='g2_fozo_cifar100_v1', meta=cfg['meta'], seeds=cfg['seeds'],
                    batch_size=BS, head_std=.001, head_lr=.0001, head_sigma=.001,
                    lozo_rank=4, lozo_interval=100, official_test_read=False, public_head_used=False)
    if (report['status'] != 'completed' or any(c[k] != v for k, v in expected.items())
            or [run['seed'] for run in report['runs']] != cfg['seeds']):
        return None
    result = {}
    for arm, name in (('C', 'fozo_head'), ('D', 'lozo_head')):
        result[arm] = {}
        for run in report['runs']:
            row = run['observations'][-1]
            if row['step'] != 50010 or row['samples'] != 200000:
                return None
            result[arm][str(run['seed'])] = row['scores'][name]
    return result


def show(report):
    cfg = report['config']
    seeds = [str(s) for s in cfg['seeds']]
    print('CIFAR-100', report['status'], '| 种子', cfg['seeds'], '| 轮数', cfg['epochs'])
    if report.get('progress'):
        print('进度', report['progress'])
    if report.get('error'):
        print('异常', report['error'])
    for split, info in report['features'].get('g2', {}).items():
        audit = info['ranges']
        print('G2', split, '| 越界', audit['failures'], '| b11 GeLU 范围', audit['sites'].get('b11.gelu_input'))
    final = dict(report.get('reference') or {})
    for arm, (source, method, lr) in ARMS.items():
        runs = report['runs'].get(arm, {})
        for seed, rows in runs.items():
            print(arm, source, method, seed, f"{rows[0]['top1']:.2%} → {rows[-1]['top1']:.2%}")
        if len(runs) == len(seeds):
            final[arm] = {s: runs[s][-1] for s in seeds}
            curve = [statistics.mean(runs[s][i]['top1'] for s in seeds) for i in range(cfg['epochs']+1)]
            print(arm, '逐轮均值含初始', ' '.join(f'{x:.2%}' for x in curve))
    if not cfg['smoke'] and not report.get('reference'):
        print('未匹配到同配置的已完成 FOZO 五轮报告，省略 C/D 对照')
    for arm, runs in sorted(final.items()):
        values = [runs[s]['top1'] for s in seeds]
        spread = f' ± {statistics.stdev(values):.2%}' if len(values) > 1 else ''
        ce = statistics.mean(runs[s]['loss'] for s in seeds)
        print(f"{arm} | Top-1 {statistics.mean(values):.2%}{spread} | CE {ce:.6f}")
    for left, right in (('A', 'B'), ('B', 'C'), ('E', 'A')):
        if left in final and right in final:
            diff = [100*(final[left][s]['top1']-final[right][s]['top1']) for s in seeds]
            print(f'{left} - {right} | {statistics.mean(diff):+.3f} pp', [round(d, 2) for d in diff])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['diagnose', 'diagnose-smoke', 'diagnose-status'])
    for key in ('student', 'checkpoint', 'output', 'archive', 'splits'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--eval-batch', type=int, default=16)
    args = p.parse_args()
    smoke = args.stage == 'diagnose-smoke'
    root = args.output / ('diagnose-smoke-v1' if smoke else 'diagnose-v1')
    path = root / 'report.json'
    if args.stage == 'diagnose-status':
        if not path.exists():
            print('未找到正式诊断报告', path)
            return
        return show(json.loads(path.read_text()))
    if args.eval_batch < 1:
        p.error('expected a positive feature batch size')
    if digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Expected the original Google ViT-B_16.npz checkpoint')
    spec, params, data, meta = prepare(args, smoke, dataset='cifar100')
    if smoke:
        for split in SPLITS[:-1]:
            data[split].indices = data[split].indices[:5]
    cfg = dict(format='cifar100_linear_v1', meta=meta, original_sha256=CHECKPOINT_SHA256,
               device=args.device, eval_batch=args.eval_batch, head_device='cpu', head_std=.001,
               arms={k: list(v) for k, v in ARMS.items()}, batch_size=BS, smoke=smoke,
               epochs=1 if smoke else 5, seeds=list(SEEDS[:1] if smoke else SEEDS))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = dict(config=cfg, features={}, runs={})
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('Diagnostic inputs changed. Use another G2_CIFAR100_OUT.')
    if not smoke:
        report['reference'] = reference(args.output/'fozo-random-5ep-v1/report.json', cfg)
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)

    def progress(**kwargs):
        report['progress'] = dict(source=source, **kwargs)
        write_json(path, report)
        emit('diagnosis_progress', **report['progress'])

    try:
        for source in ('g2', 'original'):
            pending = [(arm, seed) for arm, (src, _, _) in ARMS.items() if src == source
                       for seed in cfg['seeds'] if str(seed) not in report['runs'].get(arm, {})]
            if not pending:
                continue
            features = cached_data(root, report, data, spec, params, source, args, progress)
            for arm, seed in pending:
                rows = fit(features, spec, arm, seed, cfg['epochs'],
                           lambda **row: progress(arm=arm, seed=seed, **row))
                report['runs'].setdefault(arm, {})[str(seed)] = rows
                write_json(path, report)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report.pop('progress', None)
    report['status'] = 'smoke_only' if smoke else 'completed'
    write_json(path, report)
    show(report)


if __name__ == '__main__':
    main()
