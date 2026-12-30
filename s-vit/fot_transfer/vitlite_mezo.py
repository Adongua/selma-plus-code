"""Two-sided MeZO on the ViTLite and CIFAR splits used for linear probing."""
import argparse
import json
import math
from pathlib import Path

import torch

from . import g2_lora
from .calibrate import emit
from .g2_fozo import SEEDS
from .g2_mezo import run_experiment
from .vitlite_lp import SPLITS, inputs


def config(args, meta, sizes):
    method = args.method
    lr, sigma = (1e-5, 1e-4) if method == 'zo-sft' else (1e-4, 1e-3)
    cfg = dict(format=g2_lora.VITLITE_FORMATS[method], dataset=args.dataset,
               meta=dict(meta, smoke=args.stage == 'smoke'), device=args.device,
               batch_size=4, eval_batch=args.eval_batch, train_sizes=sizes,
               steps_per_epoch=sum(math.ceil(n/4) for n in sizes),
               head_std=.001, lr=lr, head_lr=lr, sigma=sigma,
               public_head_used=False, official_test_read=False)
    if method == 'zo-pt':
        cfg.update(tokens=3, prompt_std=.05)
    elif method == 'zo-lora':
        cfg.update(rank=4, alpha=4.)
    return cfg


def schedule(stage, steps_per_epoch):
    if stage == 'smoke':
        return 2, SEEDS[:1], 'smoke_only'
    if stage == 'pilot':
        return 1200, SEEDS[:1], 'pilot_only'
    return 5 * steps_per_epoch, SEEDS, 'completed'


@torch.no_grad()
def run(args):
    smoke = args.stage == 'smoke'
    root = args.output/args.dataset/('smoke' if smoke else 'train')/args.method
    if args.stage == 'status':
        path = root/'report.json'
        if not path.exists():
            print(f'尚无预实验或正式报告 {path}')
            return
        report = json.loads(path.read_text())
        cfg = report['config']
        if (cfg['dataset'] != args.dataset or cfg['format'] != g2_lora.VITLITE_FORMATS[args.method]
                or cfg['meta']['smoke']):
            raise ValueError(f'Unexpected ViTLite MeZO report {path}')
        g2_lora.summary(report)
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    emit('loading_vitlite', dataset=args.dataset, method=args.method, device=args.device,
         student=str(args.fixed_student), output=str(root))
    spec, params, data, meta = inputs(args, smoke)
    sizes = [len(data[name]) for name in SPLITS[:-1]]
    if sizes != [13334, 13333, 13333] or len(data['val']) != (100 if smoke else 5000):
        raise ValueError('Unexpected ViTLite CIFAR training or validation split')
    cfg = config(args, meta, sizes)
    target, seeds, status = schedule(args.stage, cfg['steps_per_epoch'])
    # Use the unscaled ViTLite coordinates for all three methods. The shared
    # trainer initializes the random head before sampling the joint direction.
    base = {k: v.to(args.device, dtype=torch.float32) for k, v in params.items()}
    emit('start', dataset=args.dataset, method=args.method, target=target, seeds=seeds,
         lr=cfg['lr'], sigma=cfg['sigma'], batch_size=cfg['batch_size'])
    report = run_experiment(root, spec, base, data, cfg, target, seeds, status,
                            trainer=g2_lora.train_seed)
    g2_lora.summary(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'pilot', 'run', 'status'))
    parser.add_argument('dataset', choices=('cifar10', 'cifar100'))
    parser.add_argument('method', choices=g2_lora.VITLITE_FORMATS)
    for key in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    args = parser.parse_args()
    if args.eval_batch < 1:
        parser.error('Provide a positive evaluation batch size')
    run(args)
