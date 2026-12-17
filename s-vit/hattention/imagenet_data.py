"""ILSVRC2012 train only. Keep the official validation images out of model selection."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import random
import re
import tarfile
import tempfile

import numpy as np
from PIL import Image
import torch

from fot_transfer.data import digest

DEVKIT = (Path(__file__).resolve().parents[2] / 'CrypTen-main/examples/mpc_imagenet'
          / 'ImageNet/data/ImageNet2012/ILSVRC2012_devkit_t12.tar.gz')
DEVKIT_SHA256 = 'b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953'
REPO = 'ILSVRC/imagenet-1k'
SIZES = dict(public=230610, val=128117, party0=307480, party1=307480, party2=307480)
SUBSETS = {
    60: ('imagenet1k_subset_v1', dict(public=50, val=10)),
    36: ('imagenet1k_subset36_v1', dict(public=30, val=6)),
}
SEED = 20261109
PREPROCESS = 'RGB shorter=256 bilinear center=224 mean=std=0.5 v1'


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def taxonomy():
    from scipy.io import loadmat
    if digest(DEVKIT) != DEVKIT_SHA256:
        raise ValueError('unexpected ImageNet devkit')
    with tarfile.open(DEVKIT) as bundle:
        data = bundle.extractfile('ILSVRC2012_devkit_t12/data/meta.mat').read()
    synsets = loadmat(io.BytesIO(data), squeeze_me=True)['synsets']
    counts = {s['WNID']: int(s['num_train_images']) for s in synsets if not s['num_children']}
    if len(counts) != 1000 or sum(counts.values()) != sum(SIZES.values()):
        raise ValueError('invalid devkit synsets')
    return dict(sorted(counts.items()))


def parquet_images(path, train, classes, stem):
    """Write only generated paths. Never use a remote file name as a path."""
    import pyarrow.parquet as pq
    data = pq.ParquetFile(path)
    columns = data.schema_arrow.names
    label_key = 'label' if 'label' in columns else 'labels'
    count = 0
    for batch in data.iter_batches(batch_size=64, columns=['image', label_key]):
        for row in batch.to_pylist():
            label = row[label_key]
            if not isinstance(label, int) or not 0 <= label < len(classes):
                raise ValueError('invalid ImageNet label')
            record = row['image']
            if isinstance(record, dict):
                wnid = re.search(r'n[0-9]{8}', record.get('path') or '')
                if wnid and wnid.group() != classes[label]:
                    raise ValueError('ImageNet label order differs from the sorted synsets')
                record = record['bytes']
            if not record:
                raise ValueError('missing embedded image')
            dest = train / classes[label] / f'{stem}-{count:06d}.JPEG'
            tmp = dest.with_suffix('.part')
            tmp.write_bytes(record)
            tmp.replace(dest)
            count += 1
    if not count or count != data.metadata.num_rows:
        raise ValueError('incomplete parquet shard')
    return count


def download(root):
    """Authenticated, pinned, restartable conversion using a temporary cache per shard."""
    from getpass import getpass
    from huggingface_hub import HfApi, get_token, hf_hub_download
    import pyarrow.parquet  # confirm the optional reader before downloading
    token = get_token() or getpass('Hugging Face read token (hidden, not saved): ').strip()
    if not token:
        raise ValueError('request access at https://huggingface.co/datasets/ILSVRC/imagenet-1k first')
    root.mkdir(parents=True, exist_ok=True)
    train = root / 'train'
    state_file = root / 'download.json'
    classes = list(taxonomy())
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if (state['repo'] != REPO or not state['revision'] or not state['shards']
                or not set(state['done']).issubset(state['shards'])):
            raise ValueError('invalid download state')
    else:
        if train.exists():
            raise FileExistsError('use a fresh directory for downloads, or use prepare on existing train/')
        info = HfApi().dataset_info(REPO, token=token)
        shards = sorted(s.rfilename for s in info.siblings
                        if re.fullmatch(r'data/train-\d+-of-\d+\.parquet', s.rfilename))
        if not info.sha or not shards or len(shards) != int(Path(shards[0]).stem.split('-')[-1]):
            raise ValueError('missing train shards or changed dataset layout')
        state = dict(repo=REPO, revision=info.sha, shards=shards, done={})
        write_json(state_file, state)
    for wnid in classes:
        (train / wnid).mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(state['shards']):
        if name in state['done']:
            continue
        print(f"train shard {i+1}/{len(state['shards'])} {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as cache:
            path = hf_hub_download(REPO, filename=name, revision=state['revision'], repo_type='dataset',
                                   cache_dir=cache, token=token)
            state['done'][name] = parquet_images(path, train, classes, Path(name).stem)
            write_json(state_file, state)
    if sum(state['done'].values()) != sum(SIZES.values()):
        raise ValueError('wrong train split size')


def allocate(counts, total):
    """Proportional integer apportionment with deterministic largest remainders."""
    size = sum(counts)
    if not 0 <= total <= size or not size:
        raise ValueError('invalid split size')
    base = [n*total//size for n in counts]
    order = sorted(range(len(counts)), key=lambda i: -(counts[i]*total % size))
    for idx in order[:total-sum(base)]:
        base[idx] += 1
    return base


def download_subset(root):
    """First 60 per class in the pinned upstream shard order, restartable."""
    import shutil
    import pyarrow.parquet as pq
    from getpass import getpass
    from huggingface_hub import HfApi, get_token, hf_hub_download
    token = get_token() or getpass('Hugging Face read token (hidden, not saved): ').strip()
    if not token:
        raise ValueError('a read token is required')
    root.mkdir(parents=True, exist_ok=True)
    train, state_file = root / 'train', root / 'subset-download.json'
    classes = list(taxonomy())
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state.get('repo') != REPO or state.get('per_class') != 60:
            raise ValueError('invalid subset state')
    else:
        if train.exists():
            raise FileExistsError('use a fresh subset root')
        info = HfApi().dataset_info(REPO, token=token)
        shards = sorted(s.rfilename for s in info.siblings if re.fullmatch(r'data/train-\d+-of-\d+\.parquet', s.rfilename))
        if not info.sha or not shards or len(shards) != int(Path(shards[0]).stem.split('-')[-1]):
            raise ValueError('unexpected shard list')
        state = dict(repo=REPO, revision=info.sha, shards=shards, done=[], per_class=60)
        write_json(state_file, state)
    for c in classes:
        (train / c).mkdir(parents=True, exist_ok=True)
    counts = {c: len(list((train / c).glob('*.JPEG'))) for c in classes}
    if max(counts.values()) > 60:
        raise ValueError('too many subset images')
    for name in state['shards']:
        if min(counts.values()) == 60:
            break
        if name in state['done']:
            continue
        if shutil.disk_usage(root).free < 15 * 1024**3:
            raise OSError('less than 15 GiB free; download stopped')
        print(json.dumps(dict(event='shard_started', shard=name, images=sum(counts.values()), minimum=min(counts.values()))), flush=True)
        with tempfile.TemporaryDirectory(dir=root) as cache:
            path = hf_hub_download(REPO, filename=name, revision=state['revision'], repo_type='dataset', cache_dir=cache, token=token)
            parquet = pq.ParquetFile(path)
            label_key = 'label' if 'label' in parquet.schema_arrow.names else 'labels'
            index = 0
            for batch in parquet.iter_batches(batch_size=64, columns=['image', label_key]):
                for row in batch.to_pylist():
                    label = row[label_key]
                    if not isinstance(label, int) or not 0 <= label < len(classes):
                        raise ValueError('invalid label')
                    c = classes[label]
                    dest = train / c / f'{Path(name).stem}-{index:06d}.JPEG'
                    index += 1
                    if dest.exists() or counts[c] >= 60:
                        continue
                    record = row['image']
                    if isinstance(record, dict):
                        wnid = re.search(r'n[0-9]{8}', record.get('path') or '')
                        if wnid and wnid.group() != c:
                            raise ValueError('label order mismatch')
                        record = record['bytes']
                    if not record:
                        raise ValueError('missing image bytes')
                    tmp = dest.with_suffix('.part')
                    tmp.write_bytes(record)
                    tmp.replace(dest)
                    counts[c] += 1
        state['done'].append(name)
        write_json(state_file, state)
    if min(counts.values()) != 60:
        raise ValueError('not enough images per class')
    print(json.dumps(dict(event='subset_complete', images=sum(counts.values()), shards=len(state['done']))), flush=True)


def prepare_subset(root, manifest, per_class=60):
    fmt, quotas = SUBSETS[per_class]
    classes = list(taxonomy())
    if manifest.exists():
        raise FileExistsError(f'split directory already exists: {manifest}')
    state = json.loads((root/'subset-download.json').read_text())
    if state.get('repo') != REPO or state.get('per_class') != 60:
        raise ValueError('invalid subset download state')
    # The downloader caps each class at 60 even when preparing a smaller split.
    counts = []
    skipped = 0
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=manifest.parent) as stage:
        stage = Path(stage)
        with (stage/'public.txt').open('w') as public, (stage/'val.txt').open('w') as val:
            for c in classes:
                names = sorted((root/'train'/c).glob('*.JPEG'))
                counts.append(len(names))
                if not per_class <= len(names) <= state['per_class']:
                    raise ValueError(f'{c}: expected {per_class} to 60 images, got {len(names)}')
                random.Random(f'{SEED}/{c}').shuffle(names)
                used = 0
                for name in names:
                    if per_class == 36:
                        try:
                            with Image.open(name) as image:
                                image.load()
                        except (OSError, ValueError, SyntaxError) as exc:
                            skipped += 1
                            print(f'Skipping unreadable image {name}: {exc}', flush=True)
                            continue
                    (public if used < quotas['public'] else val).write(f'{c}/{name.name}\n')
                    used += 1
                    if used == per_class:
                        break
                if used < per_class:
                    raise ValueError(f'{c}: need {per_class} readable images, got {used}')
                if per_class == 36 and len(counts) % 100 == 0:
                    print(json.dumps(dict(event='subset_checked', classes=len(counts),
                                          total=len(classes), skipped=skipped)), flush=True)
        hashes = {k: digest(stage/(k+'.txt')) for k in ('public', 'val')}
        sizes = {k: n * len(classes) for k, n in quotas.items()}
        desc = dict(format=fmt, sizes=sizes, sha256=hashes,
                    seed=SEED, devkit_sha256=DEVKIT_SHA256, official_val_read=False,
                    source_revision=state['revision'], selection='first 60 per class in upstream shard order')
        if per_class == 36:
            desc.update(selection='seeded shuffle of available files per class, first 36 readable',
                        available=sum(counts), minimum=min(counts), maximum=max(counts),
                        unused=sum(counts)-sum(sizes.values()), skipped_unreadable=skipped)
        write_json(stage/'manifest.json', desc)
        stage.rename(manifest)
    print(json.dumps(desc), flush=True)


def partition(counts, sizes):
    remaining = list(counts)
    result = {}
    for name, total in sizes.items():
        result[name] = allocate(remaining, total)
        remaining = [x-y for x, y in zip(remaining, result[name])]
    if any(remaining):
        raise ValueError('incomplete partition')
    return result


def prepare(root, manifest):
    counts = taxonomy()
    if manifest.exists():
        raise FileExistsError(f'split directory already exists: {manifest}')
    train = root / 'train'
    if (root / 'download.json').exists():
        state = json.loads((root / 'download.json').read_text())
        if set(state['shards']) != set(state['done']) or sum(state['done'].values()) != sum(SIZES.values()):
            raise ValueError('incomplete ImageNet download; repeat download before prepare')
    if not train.is_dir():
        raise FileNotFoundError(f'expected {train}/nXXXXXXXX/*.JPEG')
    found = {d.name for d in train.iterdir() if d.is_dir() and not d.name.startswith('.')}
    if found != set(counts):
        raise ValueError(f'expected exactly the 1000 ILSVRC2012 training synsets, got {len(found)}')
    matrix = partition(counts.values(), SIZES)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=manifest.parent) as stage:
        stage = Path(stage)
        files = {k: (stage / (k+'.txt')).open('w') for k in SIZES}
        try:
            for j, (wnid, expected) in enumerate(counts.items()):
                folder = train / wnid
                names = sorted(f.name for f in folder.iterdir()
                               if f.suffix.lower() in ('.jpeg', '.jpg', '.png') and f.is_file())
                if len(names) != expected:
                    raise ValueError(f'{folder}: expected {expected} images, found {len(names)}')
                random.Random(f'{SEED}/{wnid}').shuffle(names)
                start = 0
                for k, out in files.items():
                    end = start + matrix[k][j]
                    for name in names[start:end]:
                        if '\n' in name or '\r' in name:
                            raise ValueError('invalid file name')
                        out.write(f'{wnid}/{name}\n')
                    start = end
        finally:
            for out in files.values():
                out.close()
        hashes = {k: digest(stage / (k+'.txt')) for k in SIZES}
        desc = dict(format='imagenet1k_train_v1', sizes=SIZES, sha256=hashes, seed=SEED,
                    devkit_sha256=DEVKIT_SHA256, official_val_read=False)
        write_json(stage / 'manifest.json', desc)
        stage.rename(manifest)
    print(json.dumps(desc), flush=True)


def read_split(manifest, name):
    if name not in ('public', 'val'):
        raise ValueError('only public and internal validation splits may be read here')
    desc = json.loads((manifest / 'manifest.json').read_text())
    path = manifest / (name+'.txt')
    classes = {s: i for i, s in enumerate(taxonomy())}
    quotas = dict(SUBSETS.values()).get(desc['format'])
    if quotas:
        expected = {k: n * len(classes) for k, n in quotas.items()}
    elif desc['format'] == 'imagenet1k_train_v1':
        expected = SIZES
    else:
        raise ValueError('unknown split format')
    if (desc['sizes'] != expected or desc['devkit_sha256'] != DEVKIT_SHA256
            or desc['seed'] != SEED or digest(path) != desc['sha256'][name]):
        raise ValueError('split manifest mismatch')
    lines = path.read_text().splitlines()
    if len(set(lines)) != desc['sizes'][name] or len(lines) != desc['sizes'][name]:
        raise ValueError('invalid split size or repeated path')
    result = []
    for path in lines:
        prefix, image = path.split('/')
        if prefix not in classes or image in ('', '.', '..'):
            raise ValueError('invalid ImageNet path')
        result.append((path, classes[prefix]))
    if quotas and Counter(label for _, label in result) != dict.fromkeys(classes.values(), quotas[name]):
        raise ValueError('unbalanced subset')
    return result


def subset(rows, n, seed=SEED):
    """Seeded round robin across classes. A small prefix covers different classes."""
    if not 1 <= n <= len(rows):
        raise ValueError('invalid subset size')
    rng = random.Random(seed)
    groups = {}
    for row in rows:
        groups.setdefault(row[1], []).append(row)
    pool = list(groups.values())
    rng.shuffle(pool)
    for group in pool:
        rng.shuffle(group)
    out = []
    while len(out) < n:
        for group in pool:
            if group:
                out.append(group.pop())
                if len(out) == n:
                    break
    return out


def transform(image):
    image = image.convert('RGB')
    w, h = image.size
    w, h = (max(256, int(v*256/min(w, h))) for v in (w, h))
    image = image.resize((w, h), Image.Resampling.BILINEAR)
    x, y = (w-224)//2, (h-224)//2
    image = image.crop((x, y, x+224, y+224))
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1


class Images(torch.utils.data.Dataset):
    def __init__(self, root, rows):
        self.train = root / 'train'
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        with Image.open(self.train / path) as image:
            return transform(image), label, idx


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['download', 'prepare', 'subset-download', 'subset-prepare'])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--per-class', type=int, choices=SUBSETS,
                    help='subset-prepare only: 36 (30+6) or 60 (50+10, default)')
    a = ap.parse_args()
    if a.per_class is not None and a.stage != 'subset-prepare':
        ap.error('--per-class is only valid for subset-prepare')
    if a.stage == 'download':
        download(a.root)
    elif a.stage == 'prepare':
        prepare(a.root, a.manifest)
    elif a.stage == 'subset-download':
        download_subset(a.root)
    else:
        prepare_subset(a.root, a.manifest, a.per_class or 60)


if __name__ == '__main__':
    main()
