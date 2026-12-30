"""Linear probing on the frozen 64x64 hAttention ViTLite used for three-party experiments."""
import argparse
import fcntl
import json
from pathlib import Path

import torch

from .calibrate import emit
from .cifar100 import prepare_data
from .common import load_data, source_model
from .data import CifarData, balanced_subset, digest, make_splits
from .g2_cifar10_exact import SPLITS, run_prepared, summary


class Images(CifarData):
    def sample(self, i):
        image, label = super().sample(i)
        return image.float(), label


def inputs(args, smoke):
    if args.dataset == 'cifar10':
        archive, split, _ = load_data(args.archive, args.splits, include_test=False)
        expected = make_splits(archive['train'][1], 500, 500, 20261109)
        if any(split['indices'][name] != ids for name, ids in expected.items()):
            raise ValueError('Expected CIFAR-10 transfer split v1')
        classes = 10
    else:
        archive, split = prepare_data(args.archive, args.splits)
        classes = 100
    images = {}
    for name in SPLITS:
        ids = split['indices'][name]
        if smoke and name == 'val':
            ids = balanced_subset(ids, archive['train'][1], 100, classes=classes)
        images[name] = Images(archive, 'train', ids, 64)

    spec, params = source_model(args)
    if (len(spec['blocks']) != 9 or any(len(b['paths']) != 12 for b in spec['blocks'])
            or spec['classes'] != 200 or spec['patches'] != 256):
        raise ValueError('Expected the Tiny-ImageNet vit_9_12_64 student')
    # No upstream head and no classifier calibrated on public CIFAR images.
    params = {k: v for k, v in params.items() if not k.startswith('head.')}
    spec = dict(spec, classes=classes)
    meta = dict(architecture='vit_9_12_64', feature_dim=spec['dim'], input_size=64,
                student_sha256=digest(args.fixed_student), checkpoint_sha256=digest(args.checkpoint),
                split_sha256=digest(args.splits), archive_sha256=archive['archive_sha256'],
                head_types=[b['paths'] for b in spec['blocks']], classes=split['classes'],
                resize='bicubic', mean=[.480, .448, .397], std=[.272, .265, .274])
    return spec, params, images, meta


def run(args):
    smoke = args.stage == 'smoke'
    root = args.output/args.dataset/('smoke' if smoke else 'train')
    path = root/'report.json'
    if args.stage == 'status':
        if not path.exists():
            print(f'尚无正式报告 {path}')
            return
        report = json.loads(path.read_text())
        if report['config']['format'] != 'vitlite_lp_v1':
            raise ValueError(f'Unexpected report {path}')
        print(summary(report))
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit('loading_vitlite', dataset=args.dataset, feature_device=args.device,
             head_device='cpu', student=str(args.fixed_student), output=str(root))
        spec, params, images, meta = inputs(args, smoke)
        run_prepared(args, root, spec, params, images, meta, smoke, source='vitlite')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'run', 'status'))
    parser.add_argument('dataset', choices=('cifar10', 'cifar100'))
    for key in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    args = parser.parse_args()
    if args.eval_batch < 1:
        parser.error('Provide a positive feature batch size')
    run(args)
