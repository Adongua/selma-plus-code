"""Frozen G2 CIFAR-10 and Tiny-ImageNet probes paired with the CIFAR-100 exact Adam control."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from .calibrate import emit
from .data import digest
from .epoch_compare import epoch_batches
from .g2_cifar import prepare
from .g2_cifar100_diagnose import BS, SPLITS, Cached, cached_data
from .g2_cifar100_logits import ADAM_LR, exact_slopes
from .g2_cifar100_multiq import unpack
from .g2_fozo import SEEDS, initialize, score


@torch.no_grad()
def train_seed(root, report, data, seed, progress):
    cfg = report['config']
    device = cfg['device']
    rows = report['runs'].setdefault(str(seed), [])
    if len(rows) == cfg['epochs']+1:
        return
    if rows:
        last = rows[-1]
        path = root/last['file']
        if digest(path) != last['sha256']:
            raise ValueError(f'Changed checkpoint {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['seed'] != seed or
                state['epoch'] != len(rows)-1 or last['epoch'] != state['epoch']):
            raise ValueError('Incompatible exact Adam checkpoint')
        head = state['head'].to(device)
        steps, samples = last['step'], last['train_samples']
    else:
        spec = dict(dim=data['val'].x.shape[1], classes=cfg.get('classes', 10))
        init = initialize(spec, dict(head_std=cfg['head_std'], tokens=3, prompt_std=0.),
                          seed, device)['fozo_head']
        head = torch.cat((init['weight'], init['bias'][:, None]), 1)
        steps = samples = 0
    adam = torch.optim.Adam([head], lr=cfg['lr'])
    if rows:
        adam.load_state_dict(state['adam'])
    val = data['val']
    for epoch in range(len(rows), cfg['epochs']+1):
        if epoch:
            for _, x, y in epoch_batches(data, epoch, BS, seed):
                # Cached training features include a 1 for the bias column.
                x, y = x.to(device), y.to(device)
                logits = F.linear(x, head)
                g = exact_slopes(logits.unsqueeze(0), y)[0]
                head.grad = g.T @ x / len(y)
                adam.step()
                steps += 1
                samples += len(y)
                if steps % 2000 == 0:
                    progress(seed=seed, epoch=epoch, step=steps, train_samples=samples)
        if steps != cfg['steps_per_epoch']*epoch or samples != cfg['samples_per_epoch']*epoch:
            raise ValueError('Unexpected batch or sample count')
        metrics, _ = score(unpack(head), val.x, val.y)
        path = root/f'{seed}-epoch-{epoch}.pt'
        save(path, dict(config=cfg, head=head.cpu(), adam=adam.state_dict(), seed=seed, epoch=epoch))
        row = dict(epoch=epoch, step=steps, train_samples=samples, **metrics)
        rows.append(dict(**row, file=path.name, sha256=digest(path)))
        progress(seed=seed, **row)


def summary(report):
    cfg = report['config']
    runs = [report['runs'].get(str(seed), []) for seed in cfg['seeds']]
    lines = [f"{cfg.get('dataset', 'CIFAR-10')} exact Adam | {report['status']} | BS={BS} | lr={cfg['lr']:g}"]
    for key in ('progress', 'error'):
        if key in report:
            lines.append(f"{key} {report[key]}")
    for split, entry in report['features'].get(cfg.get('source', 'g2'), {}).items():
        lines.append(f"{split} | {entry['samples']} 张 | 越界 {entry['ranges']['failures']}")
    for seed, rows in zip(cfg['seeds'], runs):
        if rows:
            lines.append(f"{seed} | 第 {rows[-1]['epoch']} 轮 | {rows[0]['top1']:.2%} → "
                         f"{rows[-1]['top1']:.2%} | CE {rows[-1]['loss']:.6f}")
    lines.extend(['', '| 轮次 | 步数 | 累计训练样本 | 验证 Top-1 | 验证 CE | 较初始 |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: |'])
    for rows in zip(*runs):
        acc = [r['top1'] for r in rows]
        sd = f' ± {statistics.stdev(acc):.2%}' if len(acc) > 1 else ''
        ce = statistics.mean(r['loss'] for r in rows)
        gain = 100*statistics.mean(v-run[0]['top1'] for v, run in zip(acc, runs))
        first = rows[0]
        lines.append(f"| {first['epoch']} | {first['step']:,} | {first['train_samples']:,} | "
                     f"{statistics.mean(acc):.2%}{sd} | {ce:.6f} | {gain:+.2f} pp |")
    return '\n'.join(lines)


def run(args):
    smoke = args.stage == 'exact-adam-smoke'
    root = args.output/('exact-adam-smoke-v1' if smoke else 'exact-adam-v1')
    path = root/'report.json'
    if args.stage == 'exact-adam-status':
        print(summary(json.loads(path.read_text())) if path.exists() else f'未找到正式报告 {path}')
        return
    torch.set_float32_matmul_precision('highest')
    tiny = getattr(args, 'dataset', 'cifar10') == 'tiny-imagenet'
    if tiny:
        from .tiny_imagenet import prepare_tiny
        spec, params, images, meta = prepare_tiny(args, smoke)
    else:
        spec, params, images, meta = prepare(args, smoke)
    run_prepared(args, root, spec, params, images, meta, smoke)


def run_prepared(args, root, spec, params, images, meta, smoke, *, source='g2'):
    """Train on frozen CLS features, with separate caches for each backbone."""
    path = root/'report.json'
    tiny = getattr(args, 'dataset', 'cifar10') == 'tiny-imagenet'
    if smoke:
        for name in SPLITS[:-1]:
            images[name].indices = images[name].indices[:5]
    sizes = [len(images[k]) for k in SPLITS[:-1]]
    expected = [26667, 26667, 26666, 10000] if tiny else [13334, 13333, 13333, 5000]
    if not smoke and sizes + [len(images['val'])] != expected:
        raise ValueError('Unexpected train/validation split')
    cfg = dict(format='g2_cifar10_exact_adam_v1', meta=meta, device=args.device, smoke=smoke,
               seeds=list(SEEDS[:1] if smoke else SEEDS), epochs=1 if smoke else 5,
               lr=ADAM_LR, head_std=.001, batch_size=BS, eval_batch=args.eval_batch,
               steps_per_epoch=sum(math.ceil(n/BS) for n in sizes), samples_per_epoch=sum(sizes),
               official_test_read=False, public_head_used=False)
    if tiny:
        cfg.update(format='g2_tiny_imagenet_exact_adam_v1', dataset='Tiny-ImageNet', classes=200)
    if source == 'vitlite':
        cfg.update(format='vitlite_lp_v1', source=source, classes=spec['classes'],
                   dataset=f"ViTLite CIFAR-{spec['classes']}", device='cpu',
                   feature_device=args.device)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = dict(config=cfg, features={}, runs={})
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('Changed inputs or settings. Choose a new output directory.')
        if report['status'] in ('completed', 'smoke_only'):
            print(summary(report))
            return
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)

    def progress(**row):
        report['progress'] = row
        write_json(path, report)
        emit('exact_adam_progress', **row)

    try:
        data = cached_data(root, report, images, spec, params, source, args, progress)
        if cfg['device'] == 'cpu' and args.device == 'cuda':
            torch.cuda.empty_cache()
        for name in SPLITS[:-1]:
            data[name].x = F.pad(data[name].x, (0, 1), value=1.)
        val = data['val']
        data['val'] = Cached(val.x.to(cfg['device']), val.y.to(cfg['device']))
        for seed in cfg['seeds']:
            train_seed(root, report, data, seed, progress)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report.pop('progress', None)
    report['status'] = 'smoke_only' if smoke else 'completed'
    write_json(path, report)
    text = summary(report)
    (root/'summary.md').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['exact-adam', 'exact-adam-smoke', 'exact-adam-status'])
    p.add_argument('--dataset', choices=['cifar10', 'tiny-imagenet'], default='cifar10')
    for key in ('student', 'archive', 'splits', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--eval-batch', type=int, default=16)
    args = p.parse_args()
    if args.eval_batch < 1:
        p.error('expected a positive feature batch size')
    run(args)
