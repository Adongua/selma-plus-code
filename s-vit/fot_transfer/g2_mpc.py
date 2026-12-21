"""Fixed public batch, three processes. Benchmark a shared frozen CLS cache and a shared Adam head."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from hattention.imagenet_data import write_json
from hattention.vit21k import StudentOps, round_q17
from training.core import ZOConfig
from training.first_order_adam import SecretVectorAdam
from training.model import fixture, forward_prefix
from training.run import public_owner_error
from training.secure import SecretOps, check_secret, open_to, precision
from training.step_benchmark import StepBenchmark
from training.trace import ProgressTrace
from .g2_fozo import initialize
from .g2_row_adam import PlainRowAdam, batch_gram, contract, expand_row, owner_products, row_squares
from .g2_cifar100_logits import exact_slopes

OWNER = 1
SEED = 20261107
CONFIG = ZOConfig(lr=.001, beta1=.9, beta2=.999, epsilon=.01)
CLASSES = {'cifar10': 10, 'cifar100': 100, 'tiny-imagenet': 200}


def encode(spec, ops, image, zero):
    tokens = forward_prefix(spec, ops, image, zero, len(spec['blocks']))
    ops.check(tokens, 64, 'final_norm_input')
    return ops.norm(tokens, 'norm', spec['norm_eps'])[:, 0]


def public_batch(a):
    """Only ranks 0 (plaintext control) and 1 (logit recipient) read public examples."""
    from .data import digest
    from .g2_cifar import Images
    bs = a.batch_size
    if a.mode == 'synthetic':
        return None, torch.arange(bs) % CLASSES[a.dataset], {}
    if a.mode == 'fixture':
        image = torch.linspace(-.5, .5, 48*bs, dtype=torch.float64).reshape(bs, 3, 4, 4)
        return image, torch.arange(bs) % 3, {}
    from .data import make_splits
    if not a.archive.exists() or not a.splits.is_file():
        raise FileNotFoundError('Expected existing dataset and transfer split manifest')
    images = Images
    if a.dataset == 'cifar10':
        from .common import load_data
        archive, split, _ = load_data(a.archive, a.splits, include_test=False)
        if split['indices']['public'] != make_splits(archive['train'][1], 500, 500, 20261109)['public']:
            raise ValueError('Unexpected CIFAR-10 public split')
    elif a.dataset == 'cifar100':
        from .cifar100 import prepare_data
        archive, split = prepare_data(a.archive, a.splits)
    else:
        from .tiny_imagenet import TinyImages, prepare_data
        archive, split = prepare_data(a.archive, a.splits)
        images = TinyImages
    indices = split['indices']['public'][:bs]
    image, labels = next(images(archive, 'train', indices, 224).chunks(bs))
    return image, labels, dict(public_indices=indices, split_sha256=digest(a.splits))


def inputs(a):
    """P0 computes reference curves on public examples. No validation or private cache."""
    from .g2_cifar import load_source
    image, labels, meta = public_batch(a)
    if a.mode == 'synthetic':
        spec = dict(dim=768, classes=CLASSES[a.dataset], source='public-synthetic-head')
        features = torch.randn(a.batch_size, 768, generator=torch.Generator().manual_seed(42))
        return spec, {}, None, labels, features, meta
    if a.mode == 'fixture':
        from sgelu.sgelu import MU0
        from hattention.rescale_imagenet import rescale_ffn
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        spec['blocks'][0]['gelu_mu'] = .75 * MU0
        params = rescale_ffn(params, {0: .75})
    else:
        spec, params, provenance = load_source(a.student, False, classes=CLASSES[a.dataset])
        meta.update(provenance)
    ops = StudentOps(params, audit=True)
    features = encode(spec, ops, image, image.new_zeros(spec['patches'], spec['dim']))
    failures = ops.report()['failures']
    if failures:
        raise ArithmeticError(f'Public batch outside plaintext ranges: {failures}')
    weights = {k: v for k, v in params.items() if not k.startswith('head.')}
    return spec, weights, image, labels, features, meta


def plain_curve(x, y, head, steps, eps, row=False):
    h = head.clone().double()
    x = F.pad(x.double(), (0, 1), value=1.)
    if row:
        from dataclasses import replace
        adam = PlainRowAdam(replace(CONFIG, epsilon=eps))
    else:
        adam = torch.optim.Adam([h], lr=CONFIG.lr, betas=(CONFIG.beta1, CONFIG.beta2), eps=eps)
    losses = []
    for step in range(steps+1):
        logits = x @ h.T
        losses.append(F.cross_entropy(logits, y).item())
        if step < steps:
            h.grad = exact_slopes(logits[None], y)[0].T @ x / len(y)
            if row:
                h = adam.update(h, h.grad)
            else:
                adam.step()
    return losses


def combine(rows):
    def bytes_for(r):
        return r['crypten_total_bytes']/2 + r['ring_total_bytes']
    return dict(wall_s=max(r['wall_seconds'] for r in rows),
                online_est_s=max(r['online_estimate_seconds'] for r in rows),
                total_bytes=sum(map(bytes_for, rows)),
                online_est_bytes=sum(bytes_for(r) - r['crypten_preprocessing_bytes']/2
                                     - r['ring_preprocessing_bytes'] for r in rows))


def gather(local):
    ranks = [None] * 3
    dist.all_gather_object(ranks, local)
    stages = {key: combine([r[key] for r in ranks]) for key in local}
    totals = [{k: sum(stage[k] for stage in r.values()) for k in next(iter(r.values()))} for r in ranks]
    stages['total'] = combine(totals)
    return stages


def average(rows):
    return {name: {key: statistics.mean(r[name][key] for r in rows) for key in values}
            for name, values in rows[0].items()}


def summary(r):
    lines = [f"{r['mode']} / {r['dataset']} | {r['status']} | BS={r['batch_size']} | Adam ε={r['epsilon']}"]
    if r.get('adam_mode', 'coordinate') != 'coordinate':
        lines.append(f"mode {r['adam_mode']} | plain CE = row Adam | ε=1e-8 = coordinate Adam")
    for row in r['curve']:
        lines.append('step {step} | MPC CE {mpc:.6f} | plain CE {plain:.6f} | '
                     'plain ε=1e-8 CE {original:.6f} | abs gap {gap:.6f}'.format(**row))
    if 'decreasing_steps' in r:
        lines.append(f"CE decreases {r['decreasing_steps']}/{len(r['steps'])} | max CE gap {r['max_ce_gap']:.6g}")
    if 'setup' in r:
        lines.append('stage | wall s | total MB | online estimate s | online estimate MB')
        for name, v in {**r['setup'], **r.get('mean_step', {})}.items():
            lines.append(f"{name} | {v['wall_s']:.5f} | {v['total_bytes']/1e6:.5f} | "
                         f"{v['online_est_s']:.5f} | {v['online_est_bytes']/1e6:.5f}")
    if r.get('trusted_head') and 'mean_step' in r:
        v = r['mean_step']['optimizer']
        lines.append(f"TTP sees full head gradient | included IPC upload {v['ttp_upload_bytes']/1e6:.6f} MB "
                     f"download {v['ttp_download_bytes']/1e6:.6f} MB")
    if 'mean_step' in r:
        lines.append(f"mean over {len(r['steps'])-r['warmup']} updates, excluding setup and final evaluation")
    return '\n'.join(lines)


@torch.no_grad()
def run(rank, a, device, crypten, ops, meter, helper=None):
    root = a.output
    mode = getattr(a, 'adam_mode', 'coordinate')
    pooled = mode != 'coordinate'
    if pooled and helper is not None:
        raise ValueError('row Adam cannot use a trusted helper')
    full = a.mode in ('fixture', 'full')
    def save():
        if rank == 0:
            write_json(root/'report.json', report)

    def event(stage, **fields):
        if rank == 0:
            print(json.dumps(dict(stage=stage, **fields)), flush=True)

    event('public_reference')
    # Errors on P0 are propagated by mp.spawn, including the original traceback.
    package = [None]
    weights = {}
    image = features = head = labels = None
    if rank == 0:
        spec, weights, image, labels, features, meta = inputs(a)
        h = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), SEED, 'cpu')['fozo_head']
        head = torch.cat((h['weight'], h['bias'][:, None]), dim=1)
        plain = plain_curve(features, labels, head, a.steps, CONFIG.epsilon, row=pooled)
        original = plain_curve(features, labels, head, a.steps, 1e-8)
        package[0] = spec, {k: list(v.shape) for k, v in weights.items()}
        report = dict(mode=a.mode, dataset='fixture' if a.mode == 'fixture' else a.dataset,
                      status='running', device=a.device, spec=spec, source=meta,
                      public_fixed_batch=True, owner=OWNER, security_validated=False,
                      secure_backbone=full, backbone_range_checks=full, batch_size=a.batch_size,
                      encode_batch=a.encode_batch if full else None, target_steps=a.steps,
                      warmup=a.warmup, seed=SEED, lr=CONFIG.lr, epsilon=CONFIG.epsilon,
                      betas=[CONFIG.beta1, CONFIG.beta2], corrected_moments=True, head_bits=24, feature_bits=17,
                      provider=crypten.cfg.mpc.provider, curve=[], steps=[])
        report.update(trusted_head=helper is not None, adam_mode=mode,
                      second_moment_elements=spec['classes']*(2 if pooled else spec['dim']+1))
        if helper is not None:
            report.update(corrected_moments=False, ttp='local IPC, reconstructs full head gradients, FP64 Adam')
        save()
    dist.broadcast_object_list(package, src=0)
    spec, shapes = package[0]
    bs, d, c = a.batch_size, spec['dim'], spec['classes']
    if rank == OWNER:
        image, labels, _ = public_batch(a)
        labels = labels.to(device)

    def share(value, shape, bits=17, owner=0):
        if rank == owner:
            data = value.to(device=device, dtype=torch.float64).contiguous()
            data = round_q17(data) if bits == 17 else (data*2**bits).round()/2**bits
        else:
            data = torch.zeros(shape, dtype=torch.float64, device=device)
        return crypten.cryptensor(data, src=owner, precision=bits, device=device)

    dist.barrier()
    event('sharing', backbone=full)
    setup = {}
    start = meter.start()
    h = share(head, (c, d+1), 24)
    if full:
        ops.params = {k: share(weights.get(k), shape) for k, shape in shapes.items()}
    setup['model_share'] = meter.finish(start)
    event('secure_backbone' if full else 'share_precomputed_features')
    start = meter.start()
    if full:
        secret_image = share(image, (bs, *spec['image_shape']), owner=OWNER)
        zero = share(torch.zeros(spec['patches'], d), (spec['patches'], d))
        with ops.trace.heartbeat():
            batches = []
            for offset in range(0, bs, a.encode_batch):
                ops.trace.context = {'batch_offset': offset}
                batch = secret_image[offset:offset+a.encode_batch]
                batches.append(encode(spec, ops, batch, zero))
            x = batches[0] if len(batches) == 1 else crypten.cat(batches, dim=0)
    else:
        x = share(features, (bs, d))
    x = precision(x, 24)
    x = crypten.cat([x, x[:, :1]*0 + 1], dim=1)
    setup['backbone_and_input' if full else 'feature_input'] = meter.finish(start)
    if mode == 'owner-row':
        start = meter.start()
        check_secret(x[:, :-1], 32, 'feature_cache')
        setup['feature_bound'] = meter.finish(start)
    stages = gather(setup)
    stages['setup_total'] = stages.pop('total')
    if rank == 0:
        report['setup'] = stages
        save()
    event('cache_ready', setup=stages)
    if helper is not None:
        from .g2_trusted_head import exchange
    else:
        adam = SecretVectorAdam(CONFIG, corrected_moments=True)
    for step in range(a.steps+1):
        dist.barrier()
        local = {}
        start = meter.start()
        logits = open_to(x.matmul(h.t()), OWNER)
        def owner_result():
            if not torch.isfinite(logits).all():
                raise ArithmeticError('nonfinite logits')
            return F.cross_entropy(logits, labels).item(), exact_slopes(logits[None], labels)[0]/bs
        outcome = public_owner_error(OWNER, owner_result)
        if step < a.steps:
            g = share(outcome[1] if rank == OWNER else None, (bs, c), 24, OWNER)
            local['forward'] = meter.finish(start)
            start = meter.start()
            grad = g.t().matmul(x)
            local['head_gradient'] = meter.finish(start)
            start = meter.start()
            if pooled:
                if mode == 'owner-row':
                    # Charge the Gram on every update to allow reshuffling across epochs.
                    gram = batch_gram(x[:, :-1])
                    payload = None
                    if rank == OWNER:
                        rounded = (outcome[1].double()*2**24).round()/2**24
                        payload = owner_products(rounded)
                    products = share(payload, (c, bs*bs+1), 24, OWNER)
                def pool_squares(gradient):
                    if mode == 'owner-row':
                        return contract(gram, products, crypten.cat)
                    return row_squares(gradient, crypten.cat)
                h = adam.update(h, grad, pool_squares=pool_squares,
                                expand_inverse=lambda inv: expand_row(inv, d, crypten.cat))
            elif helper is None:
                h = adam.update(h, grad)
            else:
                h, sent, received = exchange(helper, h, grad)
            local['optimizer'] = meter.finish(start)
            costs = gather(local)
            if helper is not None:
                # Equal-length int64 arrays at each party. These are outside
                # CrypTen's counters. Count each payload once, in each direction.
                for stage in ('optimizer', 'total'):
                    costs[stage].update(ttp_upload_bytes=3*sent, ttp_download_bytes=3*received)
                    for key in ('online_est_bytes', 'total_bytes'):
                        costs[stage][key] += 3*(sent+received)
        # Publish only the diagnostic scalar for this public benchmark, outside timings.
        loss = torch.tensor(outcome[0] if rank == OWNER else 0., dtype=torch.float64)
        dist.broadcast(loss, src=OWNER)
        if rank == 0:
            row = dict(step=step, mpc=loss.item(), plain=plain[step], original=original[step],
                       gap=abs(loss.item()-plain[step]))
            report['curve'].append(row)
            if step < a.steps:
                report['steps'].append(costs)
            event('fixed_batch', **row)
            save()
    if rank == 0:
        curve = report['curve']
        decreased = curve[-1]['mpc'] < curve[0]['mpc']
        report.update(loss_decreased=decreased,
                      decreasing_steps=sum(prev['mpc'] > cur['mpc'] for prev, cur in zip(curve, curve[1:])),
                      max_ce_gap=max(row['gap'] for row in curve),
                      mean_step=average(report['steps'][a.warmup:]),
                      status='completed' if decreased else 'loss_not_decreased')
        save()


def worker(rank, rendezvous, a, helper=None):
    from hattention.experimental_crypten_truncation import experimental_truncation
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=rendezvous, DISTRIBUTED_BACKEND='gloo')
    device = torch.device(f'cuda:{rank}' if a.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    import crypten
    crypten.cfg.encoder.precision_bits = 17
    crypten.init(device=device)
    crypten.cfg.communicator.verbose = True
    meter = None
    try:
        trace = ProgressTrace(rank == 0 and a.mode == 'full', device)
        ops = SecretOps({}, device, trace, check_forward_ranges=True)
        meter = StepBenchmark(crypten, device, ops.base)
        meter.install()
        ops.step_benchmark = meter
        with experimental_truncation('carry_save'), crypten.no_grad():
            run(rank, a, device, crypten, ops, meter, helper)
    finally:
        if meter:
            meter.close()
        crypten.uninit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['fixture', 'synthetic', 'head', 'full'])
    p.add_argument('--dataset', choices=CLASSES, default='cifar10')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    p.add_argument('--output', type=Path, required=True)
    for field in ('archive', 'splits', 'student'):
        p.add_argument('--'+field, type=Path)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--encode-batch', type=int, help='microbatch size for the secure backbone only')
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--status', action='store_true')
    p.add_argument('--public-ttp-gradient', action='store_true',
                   help='public diagnostic only: reveal full classifier gradients to a fourth local process')
    p.add_argument('--adam-mode', choices=['coordinate', 'direct-row', 'owner-row'], default='coordinate')
    a = p.parse_args()
    if a.adam_mode != 'coordinate':
        if a.public_ttp_gradient:
            p.error('row Adam uses the three existing parties only')
        a.output = a.output.with_name(a.output.name+'-'+a.adam_mode)
    path = a.output/'report.json'
    if a.status:
        if not path.exists():
            raise SystemExit(f'No report yet: {path}')
        print(summary(json.loads(path.read_text())))
        return
    if not (0 <= a.warmup < a.steps and 1 <= a.batch_size <= 16):
        p.error('require steps > warmup >= 0 and 1 <= batch size <= 16')
    if a.encode_batch is None:
        a.encode_batch = a.batch_size
    if not 1 <= a.encode_batch <= a.batch_size:
        p.error('require 1 <= encode batch <= batch size')
    if a.mode in ('head', 'full') and not all((a.archive, a.splits, a.student)):
        p.error('expected --archive, --splits and --student')
    if a.device == 'cuda' and torch.cuda.device_count() < 3:
        p.error('need three visible CUDA devices')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            rendezvous = Path(tmp, 'store').as_uri()
            if a.public_ttp_gradient:
                from .g2_trusted_head import launch
                launch(rendezvous, a)
            else:
                mp.spawn(worker, args=(rendezvous, a), nprocs=3, join=True)
    except BaseException:
        if path.exists():
            report = json.loads(path.read_text())
            report['status'] = 'interrupted_or_failed'
            write_json(path, report)
        raise
    report = json.loads(path.read_text())
    print(summary(report))
    if not report['loss_decreased']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
