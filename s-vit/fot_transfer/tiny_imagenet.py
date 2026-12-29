"""Stratified Tiny-ImageNet-200 train splits shared by original and G2 ViT-B/16."""
import argparse
from contextlib import nullcontext
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from hattention.validate_teacher import WNID
from .data import CifarData, balanced_subset, digest, make_splits
from .g2_cifar import load_source
from .vit21k_probe import transform

# Ordered (relative path, JPEG digest) pairs from the original Tiny-ImageNet ZIP.
TRAIN_SHA256 = 'f28553c49eb65700b727dcd80cf15c50051f1c6bc67246cf8dd2dbfc44cd5d46'
SEED = 20261109


def read_train(path):
    if not path.exists():
        raise FileNotFoundError(f'Set TINY_IMAGENET_ROOT to tiny-imagenet-200 or its ZIP, missing {path}')
    h = hashlib.sha256()
    images = []
    with (ZipFile(path) if path.is_file() else nullcontext()) as archive:
        def read(name):
            if archive is None:
                return (path/name).read_bytes()
            return archive.read('tiny-imagenet-200/' + name)

        classes = sorted(read('wnids.txt').decode().splitlines())
        if len(classes) != 200 or len(set(classes)) != 200 or not all(map(WNID.fullmatch, classes)):
            raise ValueError('Expected 200 different Tiny-ImageNet WordNet IDs')
        for name in classes:
            for i in range(500):
                key = f'train/{name}/images/{name}_{i}.JPEG'
                raw = read(key)
                h.update(key.encode() + b'\0' + hashlib.sha256(raw).digest())
                images.append(raw)
            if len(images) % 10000 == 0:
                print(f'Tiny-ImageNet train {len(images)}/100000', flush=True)
    if h.hexdigest() != TRAIN_SHA256:
        raise ValueError('Unexpected Tiny-ImageNet training image bytes or label mapping')
    return images, classes


def prepare_data(path, splits):
    images, classes = read_train(path)
    labels = np.repeat(np.arange(200, dtype=np.int64), 500)
    groups = make_splits(labels, 50, 50, SEED, classes=200)
    manifest = dict(format='tiny_imagenet_train_v1', classes=classes, seed=SEED,
                    train_sha256=TRAIN_SHA256, order='sorted wnid, numeric JPEG index', indices=groups)
    if splits.exists():
        if json.loads(splits.read_text()) != manifest:
            raise ValueError(f'Incompatible Tiny-ImageNet split manifest {splits}')
    else:
        splits.parent.mkdir(parents=True, exist_ok=True)
        with splits.open('x') as f:
            json.dump(manifest, f)
    print('Tiny-ImageNet splits', {k: len(v) for k, v in groups.items()}, flush=True)
    return {'train': (images, labels)}, manifest


class TinyImages(CifarData):
    def sample(self, i):
        idx = self.indices[i]
        with Image.open(BytesIO(self.images[idx])) as image:
            if image.size != (64, 64):
                raise ValueError(f'Unexpected Tiny-ImageNet image dimensions at index {idx}')
            rgb = np.asarray(image.convert('RGB')).transpose(2, 0, 1)
        return transform(rgb), int(self.labels[idx])


def prepare_tiny(args, smoke, *, original_checkpoint=None):
    torch.set_num_threads(1)
    if original_checkpoint is None:
        spec, params, meta = load_source(args.student, smoke, classes=200)
    else:
        from .vit21k_original import load_original
        spec, params, meta = load_original(original_checkpoint, smoke, classes=200)
    archive, split = prepare_data(args.archive, args.splits)
    groups = dict(split['indices'])
    if smoke:
        groups['val'] = balanced_subset(groups['val'], archive['train'][1], 200, classes=200)
    data = {k: TinyImages(archive, 'train', ids, 224) for k, ids in groups.items() if k != 'public'}
    meta.update(split_sha256=digest(args.splits), train_sha256=TRAIN_SHA256, classes=split['classes'],
                official_test_read=False, official_val_read=False, plaintext=True)
    return spec, params, data, meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    args = parser.parse_args()
    prepare_data(args.archive, args.splits)
