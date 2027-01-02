"""Run and summarize independent, one-step ViT-B/16 three-party measurements."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import torch

from .escort_step import BASELINES, STUDY, launch
from .data import digest
from .g2_mpc import OWNER, SEED, average
from .g2_table import render
from .vit21k_probe import CHECKPOINT_SHA256

METHODS = {'sft': 'SFT', 'pt': 'Prompt Tuning', 'zo-sft': 'ESCORT (ZO-SFT)',
           'zo-pt': 'ESCORT (ZO-PT)', 'zo-lora': 'ESCORT (ZO-LoRA)', 'lp': 'ESCORT (LP)'}
COUNTS = {'sft': 85952456, 'pt': 156104, 'lp': 153800,
          'zo-sft': 85952456, 'zo-pt': 156104, 'zo-lora': 301256}
QS = (8, 16)
REPEATS = (1, 2, 3)
STAGES = ('forward', 'backward', 'optimizer', 'total')


def variants(methods=METHODS, qs=QS):
    for method in methods:
        for q in qs if method.startswith('zo-') else (0,):
            yield method, q, f'{method}-q{q}' if q else method


def check(row, method, q, repeat, smoke):
    spec = row['spec']
    expected = dict(study=STUDY, seed=SEED, repeat=repeat, owner=OWNER, method=method, q=q,
                    batch_size=4, target_steps=1, warmup=0, forward_passes=q+1,
                    prompt_tokens=3 if method in ('zo-pt', 'pt') else 0,
                    device='cpu' if smoke else 'cuda', dataset='fixture' if smoke else 'tiny-imagenet',
                    precision_bits=20 if method in BASELINES else 17)
    if not smoke:
        expected['trainable_parameters'] = COUNTS[method]
        if (spec['fixture'] or spec['dim'] != 768 or spec['classes'] != 200 or
                spec['image_shape'] != [3, 224, 224] or spec['patches'] != 196 or
                spec.get('layers', len(spec.get('blocks', []))) != 12 or
                len(row['source']['public_indices']) != 4):
            raise ValueError('Incompatible ViT-B/16 or public batch')
    if method not in BASELINES:
        expected.update(head_bits=24, range_checks=False, finished_forwards=q+1)
    if q:
        expected.update(rank=64, sigma=.001, matrix_lr=.01, vector_lr=.0001, ns_iterations=5,
                        lora_rank=4 if method == 'zo-lora' else None)
    else:
        expected.update(lr=.001, epsilon=.01)
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f'{method} repeat {repeat} incompatible {key}')
    if len(row['steps']) != 1 or not math.isfinite(row['public_ce']):
        raise ValueError('Expected exactly one measured update with finite initial CE')
    step = row['steps'][0]
    for name in STAGES:
        s = step[name]
        if (not all(math.isfinite(s[k]) and s[k] >= 0 for k in
                    ('wall_s', 'online_est_s', 'total_bytes', 'online_est_bytes'))
                or s['online_est_bytes'] > s['total_bytes'] or s['online_est_s'] > s['wall_s']):
            raise ValueError(f'Invalid costs for {name}')
    for key in ('online_est_bytes', 'total_bytes'):
        if step['total'][key] != sum(step[k][key] for k in STAGES[:-1]):
            raise ValueError('Stage communication does not add up')
    if q and any(step['backward'].values()):
        raise ValueError('Unexpected backward stage for ZO-Muon')
    return step


def publish(path, text):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def collect(root, smoke=False, expected=None, estimate=False):
    common, means, progress, warnings = dict(expected or {}), {}, [], []
    repeats = (1,) if smoke else REPEATS
    for method, q, key in variants():
        steps, states = [], []
        for repeat in repeats:
            path = root/key/str(repeat)/'report.json'
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            if r['status'] != 'completed':
                state = r['status']
                if 'finished_forwards' in r:
                    state += f" {r['finished_forwards']}/{q+1}"
                states.append(f'#{repeat} {state}')
                if state.startswith('failed'):
                    warnings.append(f'Failed {path}')
                continue
            steps.append(check(r, method, q, repeat, smoke))
            if q and r.get('estimated_probes', False) != estimate:
                raise ValueError(f'Incompatible measurement mode in {path}')
            shared = {k: r[k] for k in ('source', 'provider', 'backend', 'truncation', 'torch_version',
                                         'gpu_names', 'visible_devices')}
            if not smoke:
                shared['split'] = r['source']['split_sha256']
            if method in BASELINES:
                shared.update(checkpoint=r['checkpoint_sha256'], chunk=r['adam_chunk'])
            else:
                shared.update(student=r['student'])
                shared['student_sha256'] = r['student']['student_sha256']
            for field, value in shared.items():
                if common.setdefault(field, value) != value:
                    raise ValueError(f'Incompatible {field} in {path}')
            faults = len(r['numerical_failures'])
            states.append(f"#{repeat} CE {r['public_ce']:.5f}")
            if faults or r['public_ce'] > 20:
                warnings.append(f"{key} #{repeat} CE={r['public_ce']:.5f}, Adam range failures={faults}")
        if len(steps) == len(repeats):
            mean = average(steps)
            means[key] = [mean[s] for s in STAGES]
        progress.append(f'{key:<13} {len(steps)}/{len(repeats)}  ' + ' | '.join(states))
    title = ('CPU fixture · single update · smoke only' if smoke else
             'ViT-B/16 · Tiny-ImageNet · BS=4 · mean of 3 independent first updates')
    note = (('ZO forward extrapolated from one baseline and one probe; optimizer uses synthetic coefficients. '
             if estimate else '') +
            'Online estimates, decimal GB, single host. Forward includes all q+1 passes for ZO. '
            'LP backward includes the classifier gradient. Cost measurements only.')
    lines = [title, note, str(root), *progress, *warnings]
    for q in QS:
        rows = {m: means[key] for m, _, key in variants(qs=[q]) if key in means}
        md, tex = render(rows, METHODS)
        lines.extend(['', f'## ZO-Muon q={q}', '', md])
        if means:
            comments = ''.join('% '+s+'\n' for s in [title, note, *warnings])
            heading = r'\multicolumn{9}{c}{ZO-Muon $q='+str(q)+r'$} \\'
            tex = tex.replace(r'\toprule', r'\toprule'+'\n'+heading)
            publish(root/f'table-q{q}.tex', comments+tex+'\n')
    text = '\n'.join(lines)+'\n'
    if means:
        publish(root/'table.md', text)
    return text


def idle_snapshot(ids):
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=pci.bus_id,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    by_bus = sorted(line.split(',') for line in data.strip().splitlines())
    return [(int(by_bus[i][1]), int(by_bus[i][2])) for i in ids]


def wait_free(ids):
    # Only observe the specified cards. No reservations or changes to other jobs.
    streak = 0
    while streak < 3:
        snapshot = idle_snapshot(ids)
        idle = all(free >= 75*1024 and util <= 5 for free, util in snapshot)
        streak = streak+1 if idle else 0
        print('GPU free MiB / util %', dict(zip(ids, snapshot)), f'idle {streak}/3', flush=True)
        if streak < 3:
            time.sleep(30)


@contextmanager
def exclusive(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Already running or queued in {root}') from None
        yield


def run(a, root, smoke):
    methods = a.methods or list(METHODS)
    repeats = [1] if smoke else ([a.repeat] if a.repeat else REPEATS)
    jobs = list(variants(methods, [a.q] if a.q else QS))
    ids, expected = [], {}
    if not smoke:
        devices = os.getenv('CUDA_VISIBLE_DEVICES', '').split(',')
        if (len(devices) != 3 or not all(x.isdigit() for x in devices)
                or len(set(map(int, devices))) != 3 or torch.cuda.device_count() != 3):
            raise SystemExit('Set CUDA_VISIBLE_DEVICES to three distinct GPU numbers')
        ids = list(map(int, devices))
        required = [a.archive, a.splits]
        if any(m in BASELINES for m in methods):
            required.append(a.checkpoint)
        if any(m not in BASELINES for m in methods):
            required.extend([a.student/'best.pt', a.student/'distill.json'])
        for path in required:
            if not path.exists():
                raise FileNotFoundError(path)
        expected.update(visible_devices=','.join(devices), torch_version=str(torch.__version__),
                        split=digest(a.splits))
        if a.checkpoint in required and digest(a.checkpoint) != CHECKPOINT_SHA256:
            raise ValueError('Expected Google ImageNet-21K ViT-B_16.npz')
        if a.student/'best.pt' in required:
            expected['student_sha256'] = digest(a.student/'best.pt')
    with exclusive(root):
        collect(root, smoke, expected, a.estimate)
        for repeat in repeats:
            for method, q, key in jobs:
                output = root/key/str(repeat)
                path = output/'report.json'
                if output.exists():
                    r = json.loads(path.read_text()) if path.is_file() else {}
                    if r.get('status') == 'completed':
                        print('已完成，跳过', output, flush=True)
                        continue
                    if not a.retry:
                        raise FileExistsError(f'Incomplete job {output}. Inspect first, then use --retry')
                    output.rename(output.with_name(f'{repeat}.incomplete-{time.time_ns()}'))
                if a.wait_free and not smoke:
                    wait_free(ids)
                job = SimpleNamespace(**vars(a))
                job.output, job.repeat, job.method, job.q = output, repeat, method, q
                job.batch_size, job.chunk = 4, 2**21
                job.mode, job.device = ('fixture', 'cpu') if smoke else ('full', 'cuda')
                job.dataset = 'fixture' if smoke else 'tiny-imagenet'
                print('启动', key, f'#{repeat}', output, flush=True)
                launch(job)
                collect(root, smoke, estimate=a.estimate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'status', 'smoke'], nargs='?', default='status')
    parser.add_argument('methods', nargs='*')
    parser.add_argument('--q', type=int, choices=QS)
    parser.add_argument('--repeat', type=int, choices=REPEATS)
    parser.add_argument('--wait-free', action='store_true')
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--estimate', action='store_true', help='measure ZO stages and extrapolate probes')
    for name in ('output', 'archive', 'splits', 'checkpoint', 'student'):
        parser.add_argument('--'+name, required=True, type=Path)
    a = parser.parse_args()
    if len(set(a.methods)) != len(a.methods) or not set(a.methods) <= set(METHODS):
        parser.error('Choose distinct methods from ' + ', '.join(METHODS))
    smoke = a.command == 'smoke'
    root = a.output.resolve()
    if a.estimate:
        root = root/'estimated'
    if smoke:
        root = root/'smoke'
    if a.command != 'status':
        run(a, root, smoke)
    print(collect(root, smoke, estimate=a.estimate), flush=True)


if __name__ == '__main__':
    main()
