"""One public, unprompted sample through the real three-party forward."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from fot_transfer.data import balanced_subset, digest
from fot_transfer.vit21k_probe import load_data, transform
from training.model import PlainOps, fixture, forward, forward_prefix
from .vit21k import load_student, round_q17


def compute(spec, ops, x, prompt, first_block):
    if first_block:
        return forward_prefix(spec, ops, x, prompt, 1)
    return forward(spec, ops, x, prompt)


def public_inputs(a):
    if a.fixture:
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        if a.fixture_g2:
            from sgelu.sgelu import MU0
            from .rescale_imagenet import rescale_ffn
            params = rescale_ffn(params, {0: .75})
            spec['blocks'][0]['gelu_mu'] = .75 * MU0
        image = torch.linspace(-.5, .5, 48, dtype=torch.float64).reshape(1, 3, 4, 4)
    else:
        root = Path(a.student)
        report = json.loads((root / 'report.json').read_text())
        allowed = ('smoke_only', 'plaintext_checked') if a.first_block else ('plaintext_checked',)
        if (report.get('status') not in allowed or report['audit']['failures']
                or report['student_sha256'] != digest(root / 'best.pt')
                or report['source']['split_sha256'] != digest(a.splits)):
            raise ValueError('expected a fully audited unmodified student and the same data split')
        spec, params = load_student(root / 'best.pt')
        if a.imagenet_root:
            from .imagenet_data import Images, PREPROCESS, read_split, subset
            if (spec['classes'] != 1000 or report['source']['dataset'] != 'ImageNet-1K'
                    or report['source']['preprocessing'] != PREPROCESS):
                raise ValueError('expected ImageNet-1K student')
            public = read_split(Path(a.splits).parent, 'public')
            sample = Images(Path(a.imagenet_root), subset(public, 1))[0][0]
            image = sample.unsqueeze(0).double()
        else:
            if spec['classes'] != 10:
                raise ValueError('expected CIFAR-10 student')
            archive, split, _ = load_data(a.archive, a.splits, include_test=False)
            images, labels = archive['train']
            idx = balanced_subset(split['indices']['public'], labels, 1)[0]
            image = transform(images[idx]).unsqueeze(0).double()
    if a.first_block:
        params = {k: v for k, v in params.items() if k.startswith(('conv.', 'b0.')) or k in ('pos', 'cls')}
    prompt = image.new_zeros(spec['patches'], spec['dim'])
    expected = compute(spec, PlainOps(params), image, prompt, a.first_block)
    return spec, params, image, prompt, expected


@torch.no_grad()
def worker(rank, rendezvous, a):
    from training.run import public_owner_error
    from training.secure import SecretOps, open_to
    from training.trace import ProgressTrace
    from .experimental_crypten_truncation import experimental_truncation
    device = torch.device(f'cuda:{rank}' if a.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=rendezvous, DISTRIBUTED_BACKEND='gloo')
    import crypten
    crypten.cfg.encoder.precision_bits = 17
    crypten.init(device=device)
    try:
        inputs = public_owner_error(0, lambda: public_inputs(a))
        package = [None]
        if rank == 0:
            spec, params, image, prompt, expected = inputs
            package[0] = spec, {k: list(v.shape) for k, v in params.items()}
        dist.broadcast_object_list(package, src=0)
        spec, sizes = package[0]

        def share(shape, value):
            data = round_q17(value.to(device)) if rank == 0 else torch.zeros(shape, device=device, dtype=torch.float64)
            return crypten.cryptensor(data, src=0, precision=17, device=device)

        shared = {k: share(shape, params[k] if rank == 0 else None) for k, shape in sizes.items()}
        x = share([1] + spec['image_shape'], image if rank == 0 else None)
        z = share([spec['patches'], spec['dim']], prompt if rank == 0 else None)
        trace = ProgressTrace(rank == 0 and not a.fixture, device)
        ops = SecretOps(shared, device, trace, check_forward_ranges=True)
        with experimental_truncation('carry_save'), trace.heartbeat():
            result = open_to(compute(spec, ops, x, z, a.first_block), 0)
        if rank == 0:
            result = result.cpu()
            if not torch.isfinite(result).all():
                raise ArithmeticError('nonfinite 3PC output')
            diff = (result-expected).abs()
            report = dict(fixture=a.fixture, samples=1, security_validated=False,
                          layer_gelu_mu=[b.get('gelu_mu') for b in spec['blocks']],
                          secret_range_checks=True, first_block_only=a.first_block,
                          top1_match=None if a.first_block else bool(result.argmax() == expected.argmax()),
                          max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()),
                          relative_l2_error=float(diff.norm()/expected.norm().clamp_min(1e-12)),
                          precision_bits=17, student=a.student)
            print(json.dumps(report), flush=True)
            Path(a.output, 'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        crypten.uninit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student')
    p.add_argument('--splits')
    data = p.add_mutually_exclusive_group()
    data.add_argument('--archive')
    data.add_argument('--imagenet-root')
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--fixture-g2', action='store_true', help='rescale the public mini fixture')
    p.add_argument('--first-block', action='store_true')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.fixture_g2 and not a.fixture:
        p.error('--fixture-g2 requires --fixture')
    if not a.fixture and not all((a.student, a.splits, a.archive or a.imagenet_root)):
        p.error('expected --student, --splits and either --archive or --imagenet-root')
    if a.imagenet_root and Path(a.splits).name != 'manifest.json':
        p.error('expected --splits /path/to/manifest.json')
    if a.device == 'cuda' and torch.cuda.device_count() < 3:
        p.error('three visible CUDA devices required')
    root = Path(a.output).resolve()
    root.mkdir(parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        mp.spawn(worker, args=(Path(tmp, 'store').as_uri(), a), nprocs=3, join=True)
    result = json.loads((root / 'comparison.json').read_text())
    if result['top1_match'] is False:
        raise SystemExit('3PC Top-1 mismatch on the public example')


if __name__ == '__main__':
    main()
