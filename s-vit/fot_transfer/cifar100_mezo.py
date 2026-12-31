"""Original ViT-B/16 MeZO, fixed-step CIFAR-100 batch-size and learning-rate study."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from hattention.distill_imagenet import save
from hattention.imagenet_data import write_json
from hattention.vit21k import classify
from .calibrate import emit
from .full_zo import Directions, update
from .full_zo_study import delta_norms
from .g2_cifar import metrics, prepare
from .g2_mezo import restore_seed, run_experiment
from .vit21k_original import OriginalOps


ARMS = {'A': (64, 1e-5), 'B': (128, 1e-5), 'C': (256, 1e-5), 'D': (256, 1e-4),
        'ref4': (4, 1e-5)}
STEPS = {'smoke': 2, 'pilot': 5000, 'run': 20000}
SEED = 20261107
FORMAT = 'original_cifar100_mezo_v1'
# In addition to comparisons at equal steps, align A/B/C at 320k and 1.28M samples.
MILESTONES = (0, 500, 1000, 1250, 2000, 2500, 5000, 10000, 15000, 20000)


def crop(image, rng):
    """RandomResizedCrop for square RGB images, matching the ViT recipe without torchvision."""
    side = image.shape[-1]
    for _ in range(10):
        area = side * side * rng.uniform(.05, 1.)
        aspect = math.exp(rng.uniform(math.log(3/4), math.log(4/3)))
        w, h = round(math.sqrt(area*aspect)), round(math.sqrt(area/aspect))
        if 0 < w <= side and 0 < h <= side:
            top, left = rng.randrange(side-h+1), rng.randrange(side-w+1)
            image = image[:, top:top+h, left:left+w]
            break
    # Fallback is the entire square. Both signs will see the same resized pixels.
    rgb = Image.fromarray(image.transpose(1, 2, 0))
    return np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR))


class FullBatchOrder:
    """Index batches by absolute step so prefetch and restart never change the sampled views."""
    def __init__(self, data, seed, batch_size):
        self.parties = [data[f'party-{i}'] for i in range(3)]
        self.seed = seed
        self.batch_size = batch_size
        self.orders = {}

    def positions(self, index):
        owner, bs = index % 3, self.batch_size
        party = self.parties[owner]
        start = (index // 3) * bs
        ids = []
        # Continue into the next permutation for this owner instead of dropping its tail.
        while len(ids) < bs:
            epoch, offset = divmod(start + len(ids), len(party))
            if self.orders.get(owner, (None,))[0] != epoch:
                gen = torch.Generator().manual_seed(self.seed + 17*(epoch+1) + owner)
                self.orders[owner] = epoch, torch.randperm(len(party), generator=gen).tolist()
            order = self.orders[owner][1]
            ids.extend(order[offset:offset+bs-len(ids)])
        return owner, start, ids


class TrainBatches(FullBatchOrder):
    def indices(self, index):
        owner, start, positions = self.positions(index)
        party = self.parties[owner]
        return owner, start, [party.indices[i] for i in positions]

    def __getitem__(self, index):
        owner, start, ids = self.indices(index)
        party = self.parties[owner]
        # Per-occurrence seeds pair crops even across arms with different batch sizes.
        batch = np.empty((len(ids), 224, 224, 3), dtype=np.uint8)
        for i, image_id in enumerate(ids):
            rng = random.Random(f'{self.seed}:crop:{owner}:{start+i}')
            batch[i] = crop(party.raw_image(image_id), rng)
        return owner, torch.from_numpy(batch), torch.as_tensor(party.labels[ids], dtype=torch.long)


@torch.no_grad()
def validate(spec, ops, val, cfg):
    features, labels = [], []
    for x, y in val.chunks(cfg['eval_batch']):
        _, cls = classify(spec, ops, x.to(cfg['device']))
        features.append(cls.contiguous().cpu().double())
        labels.append(y)
    result = metrics(ops.params, (torch.cat(features), torch.cat(labels)))
    if not math.isfinite(result['loss']):
        raise ArithmeticError('Nonfinite validation CE')
    return result


@torch.no_grad()
def train_seed(root, report, spec, base, data, seed):
    cfg = report['config']
    bs = cfg['batch_size']
    checkpoint, rows, params = restore_seed(root, report, base, seed)
    ops = OriginalOps(params)
    sampler = Directions('mezo', seed, 1, 1)
    zero = base['cls'].new_zeros(spec['patches'], spec['dim'])

    def record(step):
        score = validate(spec, ops, data['val'], cfg)
        row = dict(step=step, queries=2*step, train_samples=step*bs, image_forwards=2*step*bs,
                   delta_l2=delta_norms(ops.params, base), **score)
        rows.append(row)
        save(checkpoint, dict(config=cfg, seed=seed, rows=rows, params=ops.params))
        report.pop('progress', None)
        write_json(root/'report.json', report)
        emit('step_evaluation', arm=cfg['arm'], **row)

    def advance(step, x, y):
        return update(spec, ops, x, y, zero, sampler, step, cfg['sigma'], cfg['lr'])

    train_steps(root, report, data, seed, rows, advance, record)


@torch.no_grad()
def train_steps(root, report, data, seed, rows, advance, record):
    """Use identical batches, normalization, budgets and evaluation points for original and G2."""
    cfg, target = report['config'], report['target']
    device, bs = cfg['device'], cfg['batch_size']
    if not rows:
        record(0)
    completed = rows[-1]['step']
    if completed >= target:
        return
    workers = 2 if device == 'cuda' else 0
    batches = torch.utils.data.DataLoader(
        TrainBatches(data, seed, bs), sampler=range(completed, target), batch_size=None,
        num_workers=workers, pin_memory=device == 'cuda', prefetch_factor=1 if workers else None)
    started = time.monotonic()
    for step, (owner, pixels, labels) in enumerate(batches, completed+1):
        x = pixels.to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous().float()
        x.div_(255.).sub_(.5).div_(.5)
        plus, minus, c = advance(step, x, labels.to(device))
        if step == completed+1 or step % 100 == 0:
            progress = dict(seed=seed, step=step, owner=owner, queries=2*step, train_samples=bs*step,
                            plus=plus, minus=minus, coefficient=c,
                            seconds_per_step=round((time.monotonic()-started)/(step-completed), 4))
            if device == 'cuda':
                progress['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20, 1)
            report['progress'] = progress
            write_json(root/'report.json', report)
            emit('training_progress', arm=cfg['arm'], **progress)
        if step in MILESTONES or step % 1000 == 0 or step == target:
            record(step)


def summary(report):
    cfg = report['config']
    arm = cfg['arm']
    rows = report['runs'].get(str(cfg['seed']), [])
    saved = rows[-1]['step'] if rows else '尚未验证'
    progress = report.get('progress', {})
    print(f"{arm} | 原始 ViT-B/16 CIFAR-100 MeZO | {report['status']} | BS={cfg['batch_size']} "
          f"| lr={cfg['lr']:g} | σ={cfg['sigma']:g} | 种子 {cfg['seed']} "
          f"| 进度 {progress.get('step', saved)} / {report['target']} | 已保存 {saved}")
    if 'error' in report:
        print(report['error'])
    for row in rows:
        if row['step'] in MILESTONES or row is rows[-1]:
            print(f"  {row['step']:5d} 步 | 样本 {row['train_samples']} | 批前向 {row['queries']} "
                  f"| Top-1 {row['top1']:.2%} | CE {row['loss']:.6f} "
                  f"| 位移 L2 骨干/头 {row['delta_l2']['backbone']:.3f}/{row['delta_l2']['head']:.3f}")


def run(a):
    smoke = a.stage == 'smoke'
    root = a.output/('smoke' if smoke else 'train')/a.arm
    if a.stage == 'status':
        path = root/'report.json'
        if not path.exists():
            print(f'{a.arm} 尚无正式报告 {path}')
            return
        report = json.loads(path.read_text())
        if report['config']['format'] != FORMAT or report['config']['arm'] != a.arm:
            raise ValueError(f'Unexpected MeZO report {path}')
        summary(report)
        return

    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    spec, params, data, meta = prepare(a, smoke, dataset='cifar100',
                                       original_checkpoint=a.checkpoint)
    if any(torch.count_nonzero(params['head.'+k]) for k in ('weight', 'bias')):
        raise ValueError('Expected a zero-initialized classifier')
    sizes = [len(data[f'party-{i}']) for i in range(3)]
    if sizes != [13334, 13333, 13333] or len(data['val']) != (100 if smoke else 5000):
        raise ValueError('Unexpected CIFAR-100 split')
    bs, lr = ARMS[a.arm]
    if smoke and a.device == 'cpu':
        bs = 2
    cfg = dict(format=FORMAT, arm=a.arm, seed=SEED, meta=meta, device=a.device, batch_size=bs,
               lr=lr, sigma=.001, eval_batch=64, head_init='zeros', train_sizes=sizes,
               augmentation='RandomResizedCrop(224,scale=(.05,1),ratio=(3/4,4/3))',
               sampling='round_robin_full_batches', parameters=sum(v.numel() for v in params.values()))
    base = {k: v.to(device=a.device, dtype=torch.float32) for k, v in params.items()}
    del params
    emit('start', arm=a.arm, steps=STEPS[a.stage], batch_size=bs, lr=lr,
         parameters=cfg['parameters'], path=str(root))
    status = {'smoke': 'smoke_only', 'pilot': 'pilot_only', 'run': 'completed'}[a.stage]
    report = run_experiment(root, spec, base, data, cfg, STEPS[a.stage], [SEED], status,
                            trainer=train_seed)
    summary(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*STEPS, 'status'])
    parser.add_argument('arm', choices=ARMS)
    for key in ('archive', 'splits', 'checkpoint', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run(parser.parse_args())
