"""Offline G2 reparameterization of an audited feature student, followed by paired evaluation."""
import argparse
import json
from pathlib import Path

import torch

from fot_transfer.data import digest
from sgelu.sgelu import MU0
from .distill_imagenet import audit, checked, ensure_output, save
from .imagenet_data import PREPROCESS, read_split, subset
from .vit21k import IMAGENET_FORMAT, IMAGENET_G2_FORMAT, layout, load_student, validate

SCALES = {0: .75, 11: .75}


def rescale_ffn(params, scales):
    """G2(s*z, s*mu) = s*G2(z, mu). Fold both gains into public preprocessing."""
    result = dict(params)
    for i, scale in scales.items():
        prefix = f'b{i}.'
        for name in ('fc1.weight', 'fc1.bias'):
            result[prefix+name] = params[prefix+name] * scale
        result[prefix+'fc2.weight'] = params[prefix+'fc2.weight'] / scale
    return result


def convert(spec, params):
    if spec['source'] != IMAGENET_FORMAT:
        raise ValueError('expected an unscaled ImageNet student')
    validate(spec, params)
    paths = [b['paths'] for b in spec['blocks']]
    mus = [MU0 * SCALES.get(i, 1.) for i in range(len(paths))]
    converted = layout(paths, 1000, gelu_mus=mus)
    weights = rescale_ffn(params, SCALES)
    validate(converted, weights)
    return converted, weights


def prepare(parent, out, source, epoch):
    spec, params = load_student(parent/'best.pt', 'cpu', torch.float32)
    spec, params = convert(spec, params)
    ensure_output(out, source)
    path = out/'best.pt'
    if path.exists():
        saved = checked(path, source)
        if (saved['epoch'] != epoch or saved['format'] != IMAGENET_G2_FORMAT or saved['spec'] != spec
                or saved['params'].keys() != params.keys()
                or any(not torch.equal(saved['params'][k], v) for k, v in params.items())):
            raise ValueError('existing converted model differs from its source')
    else:
        save(path, dict(format=IMAGENET_G2_FORMAT, source=source, spec=spec, params=params, epoch=epoch))
    print(json.dumps(dict(event='g2_ready', path=str(path), epoch=epoch,
                          mu=[b['gelu_mu'] for b in spec['blocks']])), flush=True)


def run(a):
    parent = Path(a.student)
    out = parent.with_name(parent.name+'-g2')
    report = json.loads((parent/'report.json').read_text())
    source = report['source']
    manifest = Path(a.manifest)
    if (source.get('comparison', {}).get('mode') != 'feature'
            or source['dataset'] != 'ImageNet-1K' or source['preprocessing'] != PREPROCESS
            or source['split_sha256'] != digest(manifest/'manifest.json')
            or report['student_sha256'] != digest(parent/'best.pt')
            or source['settings']['smoke'] != a.smoke):
        raise ValueError('expected original feature audit, unchanged best.pt and matching split')
    epoch = report['selected_epoch']
    if checked(parent/'best.pt', source)['epoch'] != epoch:
        raise ValueError('selected epoch mismatch')
    public, val = [read_split(manifest, k) for k in ('public', 'val')]
    if {p for p, _ in public}.intersection(p for p, _ in val):
        raise ValueError('overlapping public and validation images')
    public = subset(public, 64 if a.smoke else len(public))
    val = subset(val, 32 if a.smoke else len(val))
    if len(public) != source['public'] or len(val) != source['validation']:
        raise ValueError('incomplete audit split')
    source = dict(source, g2_rescale=dict(parent_sha256=report['student_sha256'],
                                          scales={str(i): s for i, s in SCALES.items()}))
    prepare(parent, out, source, epoch)
    reference = load_student(parent/'best.pt', a.device, torch.float32)
    audit(a, out, source, public, val, reference=reference)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('student', 'root', 'manifest'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('invalid batch size or worker count')
    run(args)
