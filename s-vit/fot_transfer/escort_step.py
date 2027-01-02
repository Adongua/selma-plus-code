"""Tiny-ImageNet cost diagnostic. One fresh three-party job per first update."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from hattention.experimental_crypten_truncation import experimental_truncation
from hattention.imagenet_data import write_json
from training import model
from training.first_order_adam import SecretVectorAdam
from training.secure import open_to, precision
from training.step_benchmark import StepBenchmark
from training.trace import ProgressTrace
from . import escort_muon as muon
from . import g2_baselines, g2_lora
from .g2_cifar import load_source
from .g2_fozo import initialize
from .g2_mpc import CONFIG, OWNER, SEED, gather, public_batch
from .vit21k_probe import CHECKPOINT_SHA256

STUDY = 'escort-b16-tiny-step-v1'
BASELINES = ('sft', 'pt')


def parameters(a):
    if a.mode == 'fixture':
        spec, params = model.fixture()
        meta = dict(residual_scale=.75, student_sha256='fixture')
    else:
        spec, params, meta = load_source(a.student, False, classes=200)
    spec['prompt_tokens'] = 3 if a.method == 'zo-pt' else 0
    if a.method == 'zo-sft':
        for name in ('head.weight', 'head.bias'):
            params[name].zero_()
        keys = list(params)
    elif a.method == 'lp':
        head = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), SEED, 'cpu')['fozo_head']
        keys = ['head.weight', 'head.bias']
        params.update({'head.'+k: v for k, v in head.items()})
    else:
        fmt = g2_lora.MEZO_PT_FORMAT if a.method == 'zo-pt' else g2_lora.MEZO_FORMAT
        cfg = dict(format=fmt, device='cpu', head_std=0., prompt_std=.05, rank=4)
        adapter = g2_lora.initialize_trainable(spec, cfg, SEED)
        keys = list(adapter)
        if spec['prompt_tokens']:
            adapter['prompt'] = adapter['prompt'].detach()*meta['residual_scale']
        params.update({k: v.detach() for k, v in adapter.items()})
    return spec, params, meta, keys


def features(spec, ops, x):
    tokens = model.forward_prefix(spec, ops, x, ops.params['zero'], 0)
    if spec['prompt_tokens']:
        prompts = ops.params['prompt'].unsqueeze(0).expand(x.shape[0], -1, -1)
        tokens = ops.cat([tokens[:, :1], prompts, tokens[:, 1:]], 1)
    tokens = model.forward_blocks(spec, ops, tokens, 0, len(spec['blocks']))
    return precision(ops.norm(tokens, 'norm', spec['norm_eps'])[:, 0], 24)


def measure(rank, a, crypten, device, meter, ops, metadata):
    trace = ProgressTrace(rank == 0, device)
    package, params = [None], {}
    if rank == 0:
        spec, params, meta, keys = parameters(a)
        package[0] = spec, {k: tuple(v.shape) for k, v in params.items()}, meta['residual_scale'], keys
    dist.broadcast_object_list(package, src=0)
    spec, shapes, scale, keys = package[0]
    batch, images = [None], None
    if rank == OWNER:
        images, labels, batch[0] = public_batch(a)
        labels = labels.to(device)
    dist.broadcast_object_list(batch, src=OWNER)

    def share(value, shape, bits=17, src=0):
        if rank == src:
            data = value.to(device=device, dtype=torch.double).contiguous()
            if tuple(data.shape) != tuple(shape):
                raise ValueError(f'Unexpected shape {data.shape}, expected {shape}')
            data = (data * 2**bits).round() / 2**bits
        else:
            data = torch.zeros(shape, device=device, dtype=torch.double)
        return crypten.cryptensor(data, src=src, device=device, precision=bits)

    weights = {k: share(params.pop(k, None), shape, 24 if k.startswith('head.') else 17)
               for k, shape in shapes.items()}
    shape = (spec['patches'], spec['dim'])
    weights['zero'] = share(torch.zeros(shape), shape)
    trainable = {k: weights[k] for k in keys}
    local, losses, failures = {}, [], []
    path = a.output/'report.json'
    if rank == 0:
        report = dict(metadata, spec=spec, source=batch[0], student=meta, precision_bits=17, head_bits=24,
                      trainable_parameters=sum(v.numel() for v in trainable.values()),
                      range_checks=False, method=a.method, dataset=a.dataset, device=a.device,
                      seed=SEED, batch_size=4, owner=OWNER, target_steps=1, warmup=0, steps=[],
                      cost_only=True, provider=crypten.cfg.mpc.provider)
        if a.q:
            report.update(matrix_lr=muon.MATRIX_LR, vector_lr=muon.VECTOR_LR, rank=muon.RANK,
                          sigma=muon.SIGMA, ns_iterations=5, head_init='zero',
                          lora_rank=4 if a.method == 'zo-lora' else None)
        else:
            report.update(lr=CONFIG.lr, epsilon=CONFIG.epsilon, head_init='random')

    def progress(stage, done):
        trace.location = f'{stage} {done}/{a.q+1}'
        if rank == 0:
            report.update(status=stage, finished_forwards=done)
            write_json(path, report)
            trace.event(stage, done=done, total=a.q+1, method=a.method)

    # Model provisioning is outside the step. Count one image sharing and every
    # probe, including public directions, output reconstruction and local CE.
    progress('forward', 0)
    dist.barrier()
    start = meter.start()
    with trace.heartbeat():
        x = share(images, (4, *spec['image_shape']), src=OWNER)
        if a.q:
            directions = muon.Directions(trainable, a.q, scale, device)
        scaled = bool(a.q and getattr(a, 'estimate', False))
        baseline_cost = probe_cost = None
        for i in range(2 if scaled else a.q + 1):
            if scaled and i == 1:
                baseline_cost = meter.finish(start)
                start = meter.start()
            if scaled and i == 1:
                direction_start = meter.start()
                ops.params = directions.probe(weights, i-1)
                first_direction = meter.finish(direction_start)
            else:
                ops.params = weights if not i else directions.probe(weights, i-1)
            h = features(spec, ops, x)
            if not a.q:
                h = crypten.cat([h, h[:, :1]*0+1], dim=1)
                head = crypten.cat([weights['head.weight'], weights['head.bias'].reshape(-1, 1)], dim=1)
                logits = h.matmul(head.t())
            else:
                logits = ops.linear(h, 'head')
            opened = open_to(logits, OWNER)
            if rank == OWNER:
                if not torch.isfinite(opened).all():
                    raise ArithmeticError('Nonfinite logits')
                losses.append(F.cross_entropy(opened, labels))
            ops.params = weights
            if i < a.q:
                progress('forward', i+1)
        if scaled:
            probe_cost = meter.finish(start)
            start = meter.start()
            for i in range(1, a.q):
                directions.probe(weights, i)
            if rank == OWNER:
                # Public synthetic loss differences exercise the optimizer at the
                # requested q. They do not represent a real training update.
                losses = [losses[0]] + [losses[0] + muon.SIGMA * (i+1)/a.q
                                        for i in range(a.q)]
            overhead = meter.finish(start)
            local['forward'] = {k: baseline_cost[k] + a.q*(probe_cost[k]-first_direction[k])
                                + first_direction[k] + overhead[k]
                                for k in baseline_cost}
        if not a.q:
            grad = None
            if rank == OWNER:
                grad = (opened.softmax(1)-F.one_hot(labels, spec['classes']))/4
            slope = share(grad, (4, spec['classes']), 24, OWNER)
    if not (a.q and getattr(a, 'estimate', False)):
        local['forward'] = meter.finish(start)
    if a.q:
        local['backward'] = {k: 0 for k in local['forward']}
    else:
        progress('backward', 1)
        start = meter.start()
        gradient = slope.t().matmul(h)
        local['backward'] = meter.finish(start)
    progress('optimizer', a.q+1)
    start = meter.start()
    with trace.heartbeat():
        if a.q:
            directions.update(weights, losses, rank, share)
        else:
            adam = SecretVectorAdam(CONFIG, corrected_moments=True, allow_numerical_failure=True)
            updated = adam.update(head, gradient)
            weights['head.weight'], weights['head.bias'] = updated[:, :-1], updated[:, -1]
            failures = adam.numerical_failures
    local['optimizer'] = meter.finish(start)
    result = gather(local)
    # Only the unperturbed CE of this fixed PUBLIC diagnostic batch is logged.
    loss = losses[0].cpu() if rank == OWNER else torch.zeros((), dtype=torch.double)
    dist.broadcast(loss, src=OWNER)
    if rank == 0:
        report.update(status='completed', public_ce=loss.item(), numerical_failures=failures, steps=[result],
                      estimated_probes=bool(a.q and getattr(a, 'estimate', False)))
        write_json(path, report)
        trace.event('completed', **result['total'])


def worker(rank, rendezvous, a):
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=rendezvous, DISTRIBUTED_BACKEND='gloo')
    device = torch.device(f'cuda:{rank}' if a.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    import crypten
    original = a.method in BASELINES
    crypten.cfg.encoder.precision_bits = 20 if original else 17
    crypten.cfg.functions.sqrt_nr_iters = 7
    crypten.init(device=device)
    crypten.cfg.communicator.verbose = True
    ops = None if original else muon.TransferOps({}, device)
    base = SimpleNamespace(sent_bytes=0) if original else ops.base
    meter = StepBenchmark(crypten, device, base)
    meta = dict(study=STUDY, repeat=a.repeat, q=a.q, forward_passes=a.q+1,
                backend='gloo', truncation='carry_save', torch_version=str(torch.__version__),
                visible_devices=os.getenv('CUDA_VISIBLE_DEVICES') if device.type == 'cuda' else None,
                gpu_names=[torch.cuda.get_device_name(i) for i in range(3)] if device.type == 'cuda' else [],
                prompt_tokens=3 if a.method in ('pt', 'zo-pt') else 0)
    meter.install()
    try:
        with experimental_truncation('carry_save'):
            if original:
                meta['checkpoint_sha256'] = CHECKPOINT_SHA256 if a.mode != 'fixture' else 'fixture'
                g2_baselines.measure(rank, a, crypten, device, meter, shallow=a.method == 'pt', metadata=meta)
            else:
                ops.step_benchmark = meter
                with torch.no_grad(), crypten.no_grad():
                    measure(rank, a, crypten, device, meter, ops, meta)
    finally:
        meter.close()
        crypten.uninit()


def launch(a):
    a.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = a.output/'report.json'
    write_json(path, dict(status='loading', study=STUDY, method=a.method, q=a.q, repeat=a.repeat))
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            mp.spawn(worker, args=(Path(tmp, 'store').as_uri(), a), nprocs=3, join=True)
    except BaseException as exc:
        r = json.loads(path.read_text())
        write_json(path, dict(r, status='failed', failed_stage=r['status'], error=str(exc)[-1000:]))
        raise
