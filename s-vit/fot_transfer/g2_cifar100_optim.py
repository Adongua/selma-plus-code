"""Paired optimizer comparison on the cached, frozen CIFAR-100 G2 representation."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from . import g2_cifar100_multiq as mq
from .calibrate import emit
from .data import digest
from .g2_cifar100_diagnose import BS, Cached, SPLITS
from .g2_fozo import SEEDS, initialize, score

MOMENTUM = .9
BETAS = (.9, .999)
EPS = 1e-8
ARMS = {'momentum16': 16, 'momentum32': 32, 'adam16': 16, 'adam32': 32, 'adam64': 64}
CONTROL = (16, 32, 64)


def train_mean(data):
    # Padded training features have an extra one for bias. Exclude it and all validation data.
    parts = [data[k].x[:, :-1] for k in SPLITS[:-1]]
    return sum(x.sum(0, dtype=torch.float64) for x in parts).div(sum(map(len, parts))).float()


@torch.no_grad()
def diagnose(head, val, mean):
    w, b = head[:, :-1], head[:, -1]
    raw = F.linear(val.x, w, b)
    offset = w @ mean
    true = raw.gather(1, val.y[:, None]).flatten()
    rivals = raw.scatter(1, val.y[:, None], -torch.inf).amax(1)
    margin = true-rivals
    result = dict(bias_std=float(b.std()), feature_offset_std=float(offset.std()),
                  total_offset_std=float((offset+b).std()),
                  logit_std=float(raw.std(1).mean()), mean_true_logit=float(true.mean()),
                  mean_rival_logit=float(rivals.mean()), mean_margin=float(margin.mean()),
                  margin_quantiles=torch.quantile(margin, margin.new_tensor([.1, .5, .9])).tolist(),
                  mean_confidence=float(raw.softmax(1).amax(1).mean()))
    for name, logits in [('raw', raw), ('no_bias', raw-b), ('centered', raw-offset),
                         ('centered_no_bias', raw-offset-b)]:
        result[name] = dict(top1=int((logits.argmax(1) == val.y).sum())/len(val),
                            loss=float(F.cross_entropy(logits, val.y)))
    return result


def baselines(root, cfg, val, mean):
    """Verify the previous sweep and load only its final heads, including q=1."""
    ref = json.loads((root/'report.json').read_text())
    config = ref['config']
    expected = dict(format='g2_cifar100_multiq_v1', device=cfg['device'], meta=cfg['meta'],
                    features=cfg['features'], seeds=list(SEEDS), epochs=5, smoke=False,
                    batch_size=BS, head_std=.001, lr=mq.LR, sigma=mq.SIGMA,
                    qs=list(mq.QS), official_test_read=False)
    if ref['status'] != 'completed' or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected completed multiq-v1 on matching G2 features and device')
    result = {}
    for seed in SEEDS:
        rows = ref['runs'][str(seed)]
        last = rows[-1]
        path = root/last['file']
        if (last['epoch'] != 5 or last['step'] != 50010 or last['samples'] != 200000
                or digest(path) != last['sha256']):
            raise ValueError(f'Invalid multiq baseline: {path}')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        qs = saved['qs']
        if (saved['config'] != config or saved['seed'] != seed or saved['epoch'] != 5
                or saved['heads'].shape != (len(qs), 100, len(mean)+1)
                or max(qs) != 64 or set(map(str, qs)) != set(last['scores'])):
            raise ValueError('Expected matching multiq heads drawn from a 64-direction stream')
        result[str(seed)] = {}
        for q, h in zip(qs, saved['heads']):
            result[str(seed)][f'sgd{q}'] = dict(**last['scores'][str(q)],
                                                diagnostics=diagnose(h.to(mean.device), val, mean))
    return result


@torch.no_grad()
def apply_update(heads, state, coeff, z, step):
    """Batched classical momentum, bias-corrected Adam, then any missing SGD controls."""
    grad = (coeff @ z.flatten(1)).view_as(heads)
    velocity, m, v = state
    velocity.mul_(MOMENTUM).add_(grad[:2])
    heads[:2].add_(velocity, alpha=-mq.LR)
    b1, b2 = BETAS
    m.lerp_(grad[2:5], 1-b1)
    v.mul_(b2).addcmul_(grad[2:5], grad[2:5], value=1-b2)
    denom = v.sqrt().div_((1-b2**step)**.5).add_(EPS)
    heads[2:5].addcdiv_(m, denom, value=-mq.LR/(1-b1**step))
    if len(heads) > 5:
        heads[5:].flatten(1).addmm_(coeff[5:], z.flatten(1), alpha=-mq.LR)


def evaluate(heads, arms, val, step, mean=None):
    scores = {}
    for (name, q), h in zip(arms.items(), heads):
        metrics, _ = score(mq.unpack(h), val.x, val.y)
        if mean is not None:
            metrics['diagnostics'] = diagnose(h, val, mean)
        scores[name] = dict(**metrics, loss_queries=2*q*step)
    return scores


@torch.no_grad()
def train(root, report, data, val, mean, seed):
    cfg = report['config']
    device = cfg['device']
    reused = report['baseline'].get(str(seed), {})
    arms = {**ARMS, **{f'sgd{q}': q for q in CONTROL if f'sgd{q}' not in reused}}
    spec = dict(classes=100, dim=len(mean))
    init = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), seed, device)['fozo_head']
    heads = torch.cat((init['weight'], init['bias'][:, None]), 1).repeat(len(arms), 1, 1)
    state = tuple(torch.zeros_like(h) for h in (heads[:2], heads[2:5], heads[2:5]))
    rows = report['runs'].setdefault(str(seed), [])
    path = root/'report.json'
    if not rows:
        rows.append(dict(epoch=0, step=0, samples=0, scores=evaluate(heads, arms, val, 0)))
        write_json(path, report)
    last = rows[-1]
    if last['epoch'] == cfg['epochs']:
        return
    if last['epoch']:
        checkpoint = root/last['file']
        if digest(checkpoint) != last['sha256']:
            raise ValueError('Optimizer checkpoint changed')
        obj = torch.load(checkpoint, map_location=device, weights_only=True)
        if (obj['config'] != cfg or obj['seed'] != seed or obj['epoch'] != last['epoch']
                or obj['arms'] != list(arms) or obj['step'] != last['step']):
            raise ValueError('Checkpoint settings mismatch')
        heads, state = obj['heads'], obj['state']
    step, samples = last['step'], last['samples']
    plan = mq.pairs(list(arms.values()), device)
    z = heads.new_empty(64, *heads.shape[1:])
    for epoch in range(last['epoch']+1, cfg['epochs']+1):
        for step, x, y in mq.direction_batches(data, seed, epoch, step, z, init):
            samples += len(y)
            apply_update(heads, state, mq.slopes(heads, z, x, y, plan), z, step)
            if step == 1 or step % 1000 == 0:
                if not torch.isfinite(heads).all():
                    raise ArithmeticError(f'Nonfinite heads at seed {seed} step {step}')
                report['progress'] = dict(seed=seed, epoch=epoch, step=step)
                write_json(path, report)
                emit('optimizer_progress', **report['progress'])
        scores = evaluate(heads, arms, val, step, mean if epoch == cfg['epochs'] else None)
        checkpoint = root/f'{seed}-epoch-{epoch}.pt'
        save(checkpoint, dict(config=cfg, seed=seed, arms=list(arms), epoch=epoch, step=step,
                              heads=heads.cpu(), state=tuple(t.cpu() for t in state)))
        rows.append(dict(epoch=epoch, step=step, samples=samples, scores=scores,
                         file=checkpoint.name, sha256=digest(checkpoint)))
        report.pop('progress', None)
        if device == 'cuda':
            report['peak_cuda_bytes'] = max(report.get('peak_cuda_bytes', 0),
                                            torch.cuda.max_memory_allocated())
        write_json(path, report)
        emit('optimizer_epoch', seed=seed, epoch=epoch, step=step, samples=samples,
             top1={name: row['top1'] for name, row in scores.items()})


def show(report):
    cfg = report['config']
    print('CIFAR-100 optim', report['status'], '| 种子', cfg['seeds'], '| 训练骨干前向 0')
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    if 'peak_cuda_bytes' in report:
        print(f"PyTorch 峰值显存 {report['peak_cuda_bytes']/2**20:.1f} MiB")
    final = {str(s): dict(report['baseline'].get(str(s), {})) for s in cfg['seeds']}
    for seed, rows in report['runs'].items():
        last = rows[-1]
        print(seed, '已保存', last['step'], '步', ' '.join(
            f"{k} {v['top1']:.2%}" for k, v in last['scores'].items()))
        if last['epoch'] == cfg['epochs']:
            final[seed].update(last['scores'])
    print('末步验证集 | 每组每种子训练损失查询 | 同 q 配对差按种子顺序计算')
    for q in CONTROL:
        for kind in ('sgd', 'momentum', 'adam'):
            key = f'{kind}{q}'
            rows = [r for r in final.values() if key in r and f'sgd{q}' in r]
            if not rows:
                continue
            values = [r[key]['top1'] for r in rows]
            spread = f' ± {statistics.stdev(values):.2%}' if len(rows) > 1 else ''
            ce = statistics.mean(r[key]['loss'] for r in rows)
            gains = [100*(r[key]['top1']-r[f'sgd{q}']['top1']) for r in rows]
            print(f"{key:11s} n={len(rows)} 查询 {rows[0][key]['loss_queries']} | "
                  f"Top-1 {statistics.mean(values):.2%}{spread} CE {ce:.6f} | "
                  f"较 SGD {statistics.mean(gains):+.2f} pp {[round(v, 2) for v in gains]}")
    print('末步诊断 | 原始 / 去偏置 / 特征中心化 / 两者同时 | 类间 logits 标准差 / 固定偏移标准差 / 平均分类间隔')
    for key in [f'sgd{q}' for q in mq.QS] + list(ARMS):
        ds = [r[key]['diagnostics'] for r in final.values() if key in r]
        if not ds:
            continue
        rates = [statistics.mean(d[k]['top1'] for d in ds)
                 for k in ('raw', 'no_bias', 'centered', 'centered_no_bias')]
        stats = [statistics.mean(d[k] for d in ds)
                 for k in ('logit_std', 'total_offset_std', 'mean_margin')]
        print(f'{key:11s} n={len(ds)}', ' / '.join(f'{v:.2%}' for v in rates),
              '|', ' / '.join(f'{v:.5f}' for v in stats))


def panel(root, data, cfg, reference):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root/'report.json'
    val = Cached(data['val'].x.to(cfg['device']), data['val'].y.to(cfg['device']))
    mean = train_mean(data).to(cfg['device'])
    if path.exists():
        report = json.loads(path.read_text())
        if report['config'] != cfg:
            raise ValueError('Optimizer experiment settings or input reports changed')
        if report['status'] in ('completed', 'smoke_only'):
            return show(report)
    else:
        baseline = baselines(reference, cfg, val, mean) if not cfg['smoke'] else {}
        report = dict(config=cfg, baseline=baseline, runs={})
    report['status'] = 'running'
    report.pop('error', None)
    write_json(path, report)
    try:
        for seed in cfg['seeds']:
            train(root, report, data, val, mean, seed)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_json(path, report)
        raise
    report.pop('progress', None)
    report['status'] = 'smoke_only' if cfg['smoke'] else 'completed'
    write_json(path, report)
    show(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['optim', 'optim-smoke', 'optim-status'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    smoke = args.stage == 'optim-smoke'
    root = args.output/('optim-smoke-v1' if smoke else 'optim-v1')
    if args.stage == 'optim-status':
        path = root/'report.json'
        if not path.exists():
            print('未找到正式实验', path)
            return
        return show(json.loads(path.read_text()))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data, source = mq.load_cache(args.output/'diagnose-v1', smoke)
    reference = args.output/'multiq-v1'
    cfg = dict(format='g2_cifar100_optim_v1', **source, smoke=smoke, device=args.device,
               seeds=list(SEEDS[:1] if smoke else SEEDS), epochs=1 if smoke else 5,
               batch_size=BS, lr=mq.LR, sigma=mq.SIGMA, head_std=.001, arms=ARMS,
               momentum=MOMENTUM, adam_betas=list(BETAS), adam_eps=EPS,
               backbone_calls=0, official_test_read=False,
               reference_sha256=None if smoke else digest(reference/'report.json'))
    panel(root, data, cfg, reference)


if __name__ == '__main__':
    main()
