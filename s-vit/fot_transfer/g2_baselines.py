"""Single-update standard ViT-B/16 SFT/PT controls for the public G2 diagnostic."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from hattention.imagenet_data import write_json
from training.first_order_adam import SecretVectorAdam
from training.secure import open_to
from training.standard_vit import fixture, forward
from training.step_benchmark import StepBenchmark
from training.trace import ProgressTrace
from .data import digest
from .g2_fozo import initialize
from .g2_mpc import CONFIG, OWNER, SEED, gather, public_batch
from .vit21k_probe import CHECKPOINT_SHA256


def standard_b16(path):
    """Google NPZ -> training.standard_vit layout, without the pre-logits or 21K head."""
    if digest(path) != CHECKPOINT_SHA256:
        raise ValueError('Expected Google ImageNet-21K ViT-B_16.npz')
    spec = dict(dim=768, heads=12, layers=12, patches=196, epsilon=1e-6, classes=200,
                stride=(16, 16), padding=(0, 0), image_size=224, patch_size=16,
                image_shape=[3, 224, 224], fixture=False)
    p = {}
    with np.load(path, allow_pickle=False) as f:
        def read(key):
            return torch.from_numpy(f[key]).double()

        def layer(dst, src, norm=False):
            b = read(src+'/bias').flatten()
            w = (read(src+'/scale') if norm else
                 read(src+'/kernel').reshape(-1, len(b)).t().contiguous())
            p[dst+'.weight'], p[dst+'.bias'] = w, b

        stem = 'vit.embeddings.'
        p[stem+'cls_token'] = read('cls')
        p[stem+'position_embeddings'] = read('Transformer/posembed_input/pos_embedding')
        p[stem+'patch_embeddings.projection.weight'] = read('embedding/kernel').permute(3, 2, 0, 1).contiguous()
        p[stem+'patch_embeddings.projection.bias'] = read('embedding/bias')
        for i in range(12):
            dst = f'vit.encoder.layer.{i}.'
            src = f'Transformer/encoderblock_{i}/'
            attn = src+'MultiHeadDotProductAttention_1/'
            for name in ('query', 'key', 'value'):
                layer(dst+'attention.attention.'+name, attn+name)
            layer(dst+'attention.output.dense', attn+'out')
            layer(dst+'layernorm_before', src+'LayerNorm_0', True)
            layer(dst+'layernorm_after', src+'LayerNorm_2', True)
            layer(dst+'intermediate.dense', src+'MlpBlock_3/Dense_0')
            layer(dst+'output.dense', src+'MlpBlock_3/Dense_1')
        layer('vit.layernorm', 'Transformer/encoder_norm', True)
    h = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), SEED, 'cpu')['fozo_head']
    p.update({'classifier.'+name: value.double() for name, value in h.items()})
    return spec, p


def first_step(crypten, trainable, chunk, trace):
    """Independent coordinate slices of the SAME first Adam step; no second step."""
    missing = [name for name, value in trainable.items() if value.grad is None]
    if missing:
        raise RuntimeError(f'Missing gradients for {missing}')
    w = crypten.cat([v.detach().reshape(-1) for v in trainable.values()])
    g = crypten.cat([v.grad.reshape(-1) for v in trainable.values()])
    updates, failures = [], []
    for start in range(0, w.numel(), chunk):
        size = min(chunk, w.numel()-start)
        trace.location = f'Adam {start+size}/{w.numel()}'
        adam = SecretVectorAdam(CONFIG, corrected_moments=True, allow_numerical_failure=True)
        updates.append(adam.update(w.narrow(0, start, size), g.narrow(0, start, size)))
        failures.extend(dict(item, offset=start) for item in adam.numerical_failures)
        trace.event('adam_chunk', processed=start+size, total=w.numel())
    flat = crypten.cat(updates)
    offset = 0
    for name, value in trainable.items():
        trainable[name] = flat.narrow(0, offset, value.numel()).reshape(value.shape)
        offset += value.numel()
    return failures


def measure(rank, a, crypten, device, meter, *, shallow=False, metadata=None):
    trace = ProgressTrace(rank == 0, device)
    params, package = {}, [None]
    if rank == 0:
        spec, params = fixture() if a.mode == 'fixture' else standard_b16(a.checkpoint)
        package[0] = spec, {k: list(v.shape) for k, v in params.items()}
    dist.broadcast_object_list(package, src=0)
    spec, shapes = package[0]
    batch = [None]
    if rank == OWNER:
        images, labels, batch[0] = public_batch(a)
        images, labels = images.to(device), labels.to(device)
    else:
        images = torch.zeros(4, *spec['image_shape'], dtype=torch.double, device=device)
    dist.broadcast_object_list(batch, src=OWNER)
    weights = {}
    for name, shape in shapes.items():
        w = params.pop(name).to(device) if rank == 0 else torch.zeros(shape, dtype=torch.double, device=device)
        train = a.method == 'sft' or (shallow and name.startswith('classifier.'))
        weights[name] = crypten.cryptensor(w, src=0, device=device, precision=20, requires_grad=train)
    prompt = tokens = None
    trainable = weights
    if a.method == 'pt':
        if shallow:
            init = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=.05), SEED, 'cpu')
            tokens = crypten.cryptensor(init['fozo_joint']['prompt'].to(device), src=0,
                                        precision=20, device=device, requires_grad=True)
            trainable = {k: w for k, w in weights.items() if k.startswith('classifier.')}
            trainable['prompt'] = tokens
        else:
            prompt = crypten.cryptensor(torch.zeros(spec['patches'], spec['dim'], device=device),
                                        src=0, precision=20, device=device, requires_grad=True)
            trainable = {'prompt': prompt}
    report = dict(method=a.method, dataset=a.dataset, spec=spec, source=batch[0], owner=OWNER,
                  device=a.device, batch_size=4, seed=SEED, lr=CONFIG.lr, epsilon=CONFIG.epsilon,
                  provider=crypten.cfg.mpc.provider, precision_bits=20, target_steps=1, warmup=0,
                  trainable_parameters=sum(v.numel() for v in trainable.values()),
                  adam_chunk=a.chunk, steps=[], cost_only=True)
    if metadata:
        report.update(metadata)
    local = {}

    def stage(name):
        trace.location = name
        if local:
            partial = gather(local)
            report['measured'] = partial
        if rank == 0:
            report['status'] = name
            write_json(a.output/'report.json', report)
            trace.event('stage', name=name, trainable=report['trainable_parameters'])
        dist.barrier()
        return meter.start()

    start = stage('forward')
    with trace.heartbeat():
        x = crypten.cryptensor(images, src=OWNER, device=device, precision=20)
        logits = forward(spec, weights, x, prompt, gelu_method='erf', prompt_tokens=tokens)
        if not logits.requires_grad:
            raise RuntimeError('Detached MPC logits')
        opened = open_to(logits, OWNER)
        grad = torch.zeros(4, spec['classes'], dtype=torch.double, device=device)
        if rank == OWNER:
            if not torch.isfinite(opened).all():
                raise ArithmeticError('Nonfinite logits')
            if metadata:
                ce = F.cross_entropy(opened, labels)
            grad = (opened.softmax(1)-F.one_hot(labels, spec['classes'])) / 4
        slope = crypten.cryptensor(grad, src=OWNER, device=device, precision=20)
    local['forward'] = meter.finish(start)
    if metadata:
        loss = ce.cpu() if rank == OWNER else torch.zeros((), dtype=torch.double)
        dist.broadcast(loss, src=OWNER)
        report['public_ce'] = loss.item()
    start = stage('backward')
    with trace.heartbeat():
        logits.backward(slope)
    local['backward'] = meter.finish(start)
    del logits, slope
    start = stage('optimizer')
    with trace.heartbeat(), crypten.no_grad():
        failures = first_step(crypten, trainable, a.chunk, trace)
    local['optimizer'] = meter.finish(start)
    result = gather(local)
    if rank == 0:
        report.pop('measured', None)
        report.update(status='completed', steps=[result], numerical_failures=failures)
        write_json(a.output/'report.json', report)
        trace.event('completed', benchmark=result, failure_count=len(failures))


def worker(rank, rendezvous, a):
    import crypten
    from hattention.experimental_crypten_truncation import experimental_truncation
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=rendezvous, DISTRIBUTED_BACKEND='gloo')
    device = torch.device(f'cuda:{rank}' if a.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    crypten.cfg.encoder.precision_bits = 20
    crypten.cfg.functions.sqrt_nr_iters = 7
    crypten.init(device=device)
    crypten.cfg.communicator.verbose = True
    meter = StepBenchmark(crypten, device, SimpleNamespace(sent_bytes=0))
    try:
        meter.install()
        with experimental_truncation('carry_save'):
            measure(rank, a, crypten, device, meter)
    finally:
        meter.close()
        crypten.uninit()


def launch(a):
    path = a.output/'report.json'
    a.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(path, dict(status='loading', method=a.method))
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            mp.spawn(worker, args=(Path(tmp, 'store').as_uri(), a), nprocs=3, join=True)
    except BaseException:
        report = json.loads(path.read_text())
        write_json(path, dict(report, failed_stage=report['status'], status='failed'))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('method', choices=['sft', 'pt'])
    p.add_argument('--output', type=Path, required=True)
    for name in ('checkpoint', 'archive', 'splits'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--chunk', type=int, default=2**21)
    a = p.parse_args()
    a.dataset, a.mode, a.device, a.batch_size = 'tiny-imagenet', 'full', 'cuda', 4
    if not a.archive.exists() or not a.checkpoint.is_file() or not a.splits.is_file():
        p.error('Expected ViT-B_16.npz, Tiny-ImageNet and public split manifest')
    if a.chunk <= 0 or torch.cuda.device_count() < 3:
        p.error('Require positive chunk size and three visible GPUs')
    a.output = a.output.resolve()
    launch(a)


if __name__ == '__main__':
    main()
