"""One public batch per arm. Cost diagnostics only, independent of training reports."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hattention.benchmark_vit_cuda import image_tensor
from hattention.experimental_crypten_truncation import experimental_truncation
from hattention.imagenet_data import write_json
from training import model, standard_vit, standard_vitlite
from training.secure import SecretOps, open_to, precision
from training.step_benchmark import StepBenchmark
from training.trace import ProgressTrace
from .data import digest
from .g2_baselines import standard_b16
from .g2_cifar import load_source
from .g2_fozo import initialize
from .g2_mpc import OWNER, SEED, encode, gather, public_batch
from .tiny_imagenet import prepare_data

ARMS = ('core', 'original', 'checked')
MODELS = ('b16', 'vitlite')


class ProfileOps(SecretOps):
    """Keep checks inside the pass and measure their own provider-adjusted cost."""
    def __init__(self, device, checked):
        super().__init__({}, device, check_forward_ranges=checked)
        self.checks = []

    @contextmanager
    def span(self, category, site):
        if category != 'range_check':
            with super().span(category, site):
                yield
            return
        start = self.step_benchmark.start()
        yield
        self.checks.append(self.step_benchmark.finish(start))


def load_batch(a):
    if a.mode == 'fixture' or a.model == 'b16':
        return public_batch(a)
    if not a.splits.is_file():
        raise FileNotFoundError(a.splits)
    archive, split = prepare_data(a.archive, a.splits)
    ids = split['indices']['public'][:a.batch_size]
    images, labels = archive['train']
    x = torch.cat([image_tensor(BytesIO(images[i])) for i in ids])
    return x, torch.tensor(labels[ids]), dict(public_indices=ids, split_sha256=digest(a.splits))


def load_weights(a):
    if a.mode == 'fixture':
        spec, params = standard_vitlite.fixture() if a.arm == 'original' else model.fixture()
        return spec, params, {'fixture': True}
    if a.arm == 'original':
        if a.model == 'b16':
            spec, params = standard_b16(a.checkpoint)
            return spec, params, dict(checkpoint_sha256=digest(a.checkpoint))
        spec, params = standard_vitlite.random_backbone(a.mpcvit_root, SEED)
        return spec, params, dict(initialization='random', seed=SEED)
    if a.model == 'b16':
        return load_source(a.student, False, classes=200)
    spec, params = model.load_backbone(a.lite_checkpoint, a.mpcvit_root, a.fixed_student)
    if (spec['dim'], spec['patches'], spec['classes'], len(spec['blocks'])) != (192, 256, 200, 9):
        raise ValueError('Expected a fixed Tiny-ImageNet ViTLite student')
    return spec, params, dict(student_sha256=digest(a.fixed_student),
                              checkpoint_sha256=digest(a.lite_checkpoint))


def measure(rank, a, crypten, device, meter, ops):
    original = a.arm == 'original'
    bits = 20 if original else 17
    trace = ProgressTrace(rank == 0, device)
    package, params = [None], {}
    if rank == 0:
        spec, params, source = load_weights(a)
        # Use the same initial classifier across the three arms for this architecture.
        head = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.), SEED, 'cpu')['fozo_head']
        if original:
            name = 'classifier' if a.model == 'b16' else 'head'
            params.update({name+'.'+k: v for k, v in head.items()})
        else:
            params.pop('head.weight')
            params.pop('head.bias')
            params['classifier'] = torch.cat((head['weight'], head['bias'][:, None]), 1)
        package[0] = spec, {k: list(v.shape) for k, v in params.items()}
    dist.broadcast_object_list(package, src=0)
    spec, shapes = package[0]
    batch, images = [None], None
    if rank == OWNER:
        images, labels, batch[0] = load_batch(a)
        if list(images.shape) != [a.batch_size, *spec['image_shape']]:
            raise ValueError('Unexpected input shape')
        images = images.double().to(device)
    dist.broadcast_object_list(batch, src=OWNER)

    def share(value, shape, owner, scale):
        if rank == owner:
            value = value.to(device=device, dtype=torch.double).contiguous()
            if not original:
                value = (value * 2**scale).round() / 2**scale
        else:
            value = torch.zeros(shape, device=device, dtype=torch.double)
        return crypten.cryptensor(value, src=owner, device=device, precision=scale)

    weights = {k: share(params.pop(k, None), shape, 0, 24 if k == 'classifier' else bits)
               for k, shape in shapes.items()}
    if not original:
        ops.params = weights
        shape = (spec['patches'], spec['dim'])
        zero = share(torch.zeros(shape), shape, 0, bits)
    if rank == 0:
        report = dict(status='measuring', model=a.model, arm=a.arm, source=source, batch=batch[0],
                      batch_size=a.batch_size, dataset=a.dataset, device=device.type, seed=SEED,
                      provider=crypten.cfg.mpc.provider, visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                      precision_bits=bits, head_bits=20 if original else 24, spec=spec, cost_only=True,
                      forward_passes=1, range_checks=ops.check_forward_ranges, backend='gloo',
                      torch_version=str(torch.__version__), truncation='carry_save',
                      gpu_names=[torch.cuda.get_device_name(i) for i in range(3)]
                      if device.type == 'cuda' else [])
        write_json(a.path, report)
        trace.event('forward_started', model=a.model, arm=a.arm)
    local = {}
    dist.barrier()
    with trace.heartbeat():
        start = meter.start()
        x = share(images, (a.batch_size, *spec['image_shape']), OWNER, bits)
        local['input'] = meter.finish(start)
        start = meter.start()
        if original:
            module = standard_vit if a.model == 'b16' else standard_vitlite
            logits = module.forward(spec, weights, x, gelu_method='erf')
        else:
            features = precision(encode(spec, ops, x, zero), 24)
            features = crypten.cat([features, features[:, :1]*0 + 1], dim=1)
            logits = features.matmul(weights['classifier'].t())
        local['model'] = meter.finish(start)
        start = meter.start()
        opened = open_to(logits, OWNER)
        local['output'] = meter.finish(start)
    costs = gather(local)
    if ops.checks:
        # Nested measurements are diagnostic only. Never add them to the total twice.
        costs['checks_in_model'] = gather({'checks': {
            key: sum(c[key] for c in ops.checks) for key in ops.checks[0]}})['checks']
    loss = torch.zeros((), dtype=torch.float64)
    if rank == OWNER:
        loss.copy_(torch.nn.functional.cross_entropy(opened.cpu(), labels))
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite output on the public batch')
    dist.broadcast(loss, src=OWNER)
    if rank == 0:
        report.update(status='completed', costs=costs, checks=len(ops.checks), public_ce=loss.item())
        write_json(a.path, report)
        trace.event('completed', model=a.model, arm=a.arm, **costs['total'])


def worker(rank, rendezvous, a):
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=rendezvous, DISTRIBUTED_BACKEND='gloo')
    device = torch.device('cpu' if a.mode == 'fixture' else f'cuda:{rank}')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    import crypten
    crypten.cfg.encoder.precision_bits = 20 if a.arm == 'original' else 17
    crypten.cfg.functions.sqrt_nr_iters = 7
    crypten.init(device=device)
    crypten.cfg.communicator.verbose = True
    ops = ProfileOps(device, a.arm == 'checked')
    meter = StepBenchmark(crypten, device, ops.base)
    meter.install()
    ops.step_benchmark = meter
    try:
        with experimental_truncation('carry_save'), torch.no_grad(), crypten.no_grad():
            measure(rank, a, crypten, device, meter, ops)
    finally:
        meter.close()
        crypten.uninit()


def launch(a):
    if a.path.parent.exists():
        if a.path.exists() and json.loads(a.path.read_text())['status'] == 'completed':
            print('已完成，跳过', a.path, flush=True)
            return
        raise FileExistsError(f'已有未完成实验 {a.path.parent}，请检查进程和报告，重测请指定新的 MPC_FORWARD_OUT')
    a.path.parent.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(a.path, dict(status='loading', model=a.model, arm=a.arm))
    print('启动', a.model, a.arm, a.path, flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=a.path.parent) as tmp:
            mp.spawn(worker, args=(Path(tmp, 'store').as_uri(), a), nprocs=3, join=True)
    except BaseException as exc:
        report = json.loads(a.path.read_text())
        write_json(a.path, dict(report, status='failed', error=str(exc)[-500:]))
        raise


def summary(root):
    rows = {}
    lines = [f'{root.name} | 单次前向 | BS=4 | {root}',
             '方法 | 阶段 | 实际 s | 总 GB | 在线估计 s | 在线估计 GB']
    for arm in ARMS:
        path = root/arm/'report.json'
        if not path.exists():
            lines.append(f'{arm} | 未运行')
            continue
        r = json.loads(path.read_text())
        if r['status'] != 'completed':
            lines.append(f"{arm} | {r['status']} {r.get('error', '')}")
            continue
        rows[arm] = r
        for stage, v in r['costs'].items():
            lines.append(f"{arm} | {stage} | {v['wall_s']:.4f} | {v['total_bytes']/1e9:.6f} | "
                         f"{v['online_est_s']:.4f} | {v['online_est_bytes']/1e9:.6f}")
        lines.append(f"{arm} | 范围检查 {r['checks']} 次 | 公开批 CE {r['public_ce']:.6f}")
    if not rows:
        return '\n'.join(lines)
    reference = next(iter(rows.values()))
    for key in ('model', 'dataset', 'batch', 'batch_size', 'device', 'visible_devices',
                'seed', 'provider', 'backend', 'truncation', 'torch_version', 'gpu_names'):
        if any(r[key] != reference[key] for r in rows.values()):
            raise ValueError(f'Incompatible {key} in {root}')
    if 'core' in rows and 'checked' in rows:
        core, checked = rows['core'], rows['checked']
        if any(core[k] != checked[k] for k in ('source', 'spec', 'precision_bits', 'head_bits')):
            raise ValueError('Optimized arms must use the same checkpoint and precision')
        delta = checked['costs']['total']['online_est_bytes'] - core['costs']['total']['online_est_bytes']
        measured = checked['costs']['checks_in_model']['online_est_bytes']
        lines.append(f'含检查减去纯前向 {delta/1e9:.6f} GB | 检查内部计量 {measured/1e9:.6f} GB')
        if delta != measured:
            lines.append('警告：两次测量的通信量差与检查计数不一致')
    if reference['dataset'] == 'fixture':
        lines.append('CPU 小模型流程验证，不计入正式加速比。')
    elif 'original' in rows:
        for arm in ('core', 'checked'):
            if arm in rows:
                ref, test = (rows[k]['costs']['total'] for k in ('original', arm))
                lines.append(f"original / {arm} | 在线时间 {ref['online_est_s']/test['online_est_s']:.2f}× "
                             f"| 在线通信 {ref['online_est_bytes']/test['online_est_bytes']:.2f}×")
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', default='status', choices=['run', 'status', 'smoke'])
    p.add_argument('target', nargs='?', default='b16', choices=[*MODELS, 'both'])
    p.add_argument('variant', nargs='?', default='all', choices=[*ARMS, 'all'])
    for key in ('output', 'archive', 'splits', 'checkpoint', 'student', 'mpcvit-root',
                'lite-checkpoint', 'fixed-student'):
        p.add_argument('--'+key, required=True, type=Path)
    a = p.parse_args()
    a.batch_size = 4
    smoke = a.command == 'smoke'
    a.dataset = 'fixture' if smoke else 'tiny-imagenet'
    a.mode = 'fixture' if smoke else 'full'
    if a.command == 'run' and torch.cuda.device_count() < 3:
        p.error('三个参与方各需要一张可见 GPU')
    targets = MODELS if a.target == 'both' else (a.target,)
    for a.model in (('fixture',) if smoke else targets):
        root = a.output.resolve()/a.model
        if a.command != 'status':
            for a.arm in (ARMS if a.variant == 'all' else (a.variant,)):
                a.path = root/a.arm/'report.json'
                launch(a)
        print(summary(root), flush=True)


if __name__ == '__main__':
    main()
