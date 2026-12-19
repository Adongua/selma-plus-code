"""Fetch the pinned Toronto CIFAR-100 Python archive and build fine-label splits."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import subprocess
import tarfile

import numpy as np

from .data import digest, make_splits


URL = 'https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz'
# Toronto Python release, independently pinned by keras/src/datasets/cifar100.py.
SHA256 = '85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7'
SIZE = 169001437
SEED = 20261109


def download(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name+'.part')
    if not partial.exists() or partial.stat().st_size < SIZE:
        subprocess.run(['curl', '--fail', '--location', '--proto', '=https',
                        '--connect-timeout', '20', '--retry', '3', '--continue-at', '-',
                        '--output', str(partial), URL], check=True)
    if digest(partial) != SHA256:
        raise ValueError(f'CIFAR-100 download checksum mismatch. Inspect {partial} before retrying.')
    # Publish without replacing another archive.
    path.hardlink_to(partial)
    partial.unlink()


def read_train(path):
    # Only deserialize the exact bytes we verified. Never unpickle the test split.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f'CIFAR-100 SHA-256 mismatch: {path}. Existing file left untouched.')
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
        def load(name):
            member = tar.getmember('cifar-100-python/'+name)
            if not member.isfile():
                raise ValueError('expected a regular archive member')
            return pickle.load(tar.extractfile(member), encoding='bytes')
        names = [s.decode() for s in load('meta')[b'fine_label_names']]
        train = load('train')
    x = train[b'data']
    y = np.asarray(train[b'fine_labels'], dtype=np.int64)
    if (len(names) != 100 or len(set(names)) != 100 or x.shape != (50000, 3072)
            or x.dtype != np.uint8 or y.shape != (50000,)
            or not np.array_equal(np.bincount(y), np.full(100, 500))):
        raise ValueError('invalid CIFAR-100 training images or fine labels')
    return {'train': (x.reshape(-1, 3, 32, 32), y), 'archive_sha256': SHA256}, names


def prepare_data(path, splits):
    download(path)
    archive, names = read_train(path)
    groups = make_splits(archive['train'][1], 50, 50, SEED, classes=100)
    split = dict(format='cifar100_transfer_splits_v1', classes=names, label='fine', seed=SEED,
                 archive_sha256=SHA256, indices=groups)
    if splits.exists():
        if json.loads(splits.read_text()) != split:
            raise ValueError(f'CIFAR-100 split mismatch. Existing file left untouched: {splits}')
    else:
        splits.parent.mkdir(parents=True, exist_ok=True)
        with splits.open('x') as out:
            json.dump(split, out, sort_keys=True)
    print('Verified CIFAR-100', path, 'SHA-256', SHA256, flush=True)
    print('Fine labels', len(names), '|', {k: len(v) for k, v in groups.items()}, '|', splits, flush=True)
    return archive, split


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    a = parser.parse_args()
    prepare_data(a.archive, a.splits)
