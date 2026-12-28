"""CPU checks for full-model two-sided updates, group rates and continuation."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.model import fixture, forward
from . import g2_cifar, g2_mezo, g2_mezo_group
from .full_zo import Directions


class MiniImages:
    def __init__(self, seed):
        self.x = torch.randn(5, 3, 4, 4, generator=torch.Generator().manual_seed(seed))*.1
        self.y = torch.arange(5) % 3

    def __len__(self):
        return len(self.y)

    def sample(self, i):
        return self.x[i], int(self.y[i])

    def chunks(self, batch):
        yield from zip(self.x.split(batch), self.y.split(batch))


class MezoTests(unittest.TestCase):
    @patch.dict(g2_cifar.SCALES, {0: .75}, clear=True)
    def test_group_rates_change_only_update(self):
        spec, params = fixture()
        images = MiniImages(3)
        x, y = images.x.double(), images.y
        zero = params['cls'].new_zeros(spec['patches'], spec['dim'])
        sampler = g2_cifar.ScaledDirections('mezo', 17, .02)
        z = sampler.sample(params, 1)
        reference = None
        for head_lr in (None, 1e-6, 3e-5):
            ops = g2_mezo.StudentOps(params)
            with patch('fot_transfer.full_zo.forward', wraps=forward) as calls:
                probes = g2_mezo.update(spec, ops, x, y, zero, sampler, 1, 1e-4, 1e-6,
                                        head_lr=head_lr)
            self.assertEqual(calls.call_count, 2)
            if reference is None:
                reference = probes
            self.assertEqual(probes, reference)
            self.assertNotEqual(probes[2], 0.)
            for k, p in params.items():
                rate = head_lr if head_lr and k.startswith('head.') else 1e-6
                self.assertTrue(torch.equal(ops.params[k], torch.add(p, z[k], alpha=-rate*probes[2])))

    def test_group_schedule_and_statistics(self):
        cfg = dict(steps_per_epoch=10002, eval_interval=1000)
        steps = [i for i in range(20005) if g2_mezo.evaluation_due(i, 20004, cfg)]
        self.assertEqual(steps, sorted([*range(0, 20001, 1000), 400, 1200, 4800, 10002, 20004]))
        row = dict(delta_l2=dict(backbone=2., head=1.))
        g2_mezo.diagnostics(row, dict(backbone=8., head=.5), [-3., 4.],
                            dict(sites={'b0.rsa.denominator': [.01, 4], 'logits': [0, 1]}))
        self.assertEqual(row['relative_l2'], dict(backbone=.25, head=2.))
        self.assertEqual(row['coefficient'], dict(count=2, mean=.5, mean_abs=3.5,
                                                  max_abs=4., rms=12.5**.5))
        self.assertEqual(row['sites'], {'b0.rsa.denominator': [.01, 4]})

    @patch.dict(g2_cifar.SCALES, {0: .75}, clear=True)
    @patch('fot_transfer.g2_cifar.emit')
    @patch('fot_transfer.g2_mezo.emit')
    def test_group_resume_preserves_windows(self, *_):
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        spec['blocks'][0]['gelu_mu'] = 2.
        base = {k: v.float() for k, v in params.items()}
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(4)
        cfg = dict(meta=dict(residual_scale=.02), device='cpu', head_std=.001, batch_size=4,
                   lr=1e-6, head_lr=3e-5, sigma=1e-4, eval_batch=4, steps_per_epoch=6, eval_interval=4)
        seed = g2_mezo_group.SEED
        def run(root, target):
            return g2_mezo.run_experiment(root, spec, base, data, cfg, target, [seed], 'completed')
        with TemporaryDirectory() as base_dir:
            a, b = Path(base_dir)/'a', Path(base_dir)/'b'
            run(a, 4)
            resumed = run(a, 12)
            self.assertEqual(resumed, run(b, 12))
            rows = resumed['runs'][str(seed)]
            self.assertEqual([r['step'] for r in rows], [0, 4, 6, 8, 12])
            self.assertEqual([r['coefficient']['count'] for r in rows[1:]], [4, 2, 2, 4])
            self.assertEqual(rows[-1]['queries'], 24)
            self.assertIn('b0.gelu_input', rows[-1]['sites'])
            self.assertIn('b0.rsa.denominator', rows[-1]['sites'])
            with patch('fot_transfer.g2_mezo.update', side_effect=AssertionError):
                self.assertEqual(run(a, 12), resumed)

    def test_read_only_matched_reference(self):
        seed = str(g2_mezo_group.SEED)
        cfg = dict(format='g2_mezo_v1', meta=dict(smoke=False), lr=3e-5, sigma=1e-4,
                   steps_per_epoch=10002, batch_size=4, head_std=.001)
        row = dict(step=20004, queries=40008, top1=.1176, loss=2.306213, failures=[],
                   delta_l2=dict(backbone=225., head=2.9))
        old = dict(config=cfg, status='completed', runs={seed: [row, dict(row, step=50010)]})
        with TemporaryDirectory() as base_dir:
            root = Path(base_dir)
            ref = root/'old.json'
            (root/'B').mkdir()
            for sigma in (1e-4, 1e-3):
                cfg['sigma'] = sigma
                ref.write_text(json.dumps(old))
                new = dict(old, config=dict(cfg, lr=1e-5, head_lr=1e-5, sigma=1e-4))
                (root/'B'/'report.json').write_text(json.dumps(new))
                with redirect_stdout(io.StringIO()) as out:
                    g2_mezo_group.status(root, ['B'], ref, False)
                self.assertEqual(ref.read_text(), json.dumps(old))
                self.assertEqual('仅取前两轮' in out.getvalue(), sigma == 1e-4)
                self.assertNotIn('50010', out.getvalue())

    def test_group_plan(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(stage='mezo-group', output=Path(directory),
                                   arms=list(g2_mezo_group.RATES))
            prepared = (None, None, None, dict(steps_per_epoch=10002))
            with patch.object(g2_mezo_group, 'inputs', return_value=prepared), \
                    patch.object(g2_mezo_group, 'run_experiment') as launch, \
                    patch.object(g2_mezo_group, 'describe'), redirect_stdout(io.StringIO()):
                g2_mezo_group.run(args)
            self.assertEqual(launch.call_count, 4)
            rates = {}
            for call in launch.call_args_list:
                path, _, _, _, cfg, target, seeds, status = call.args
                self.assertEqual((target, seeds, status), (20004, [20261107], 'completed'))
                self.assertEqual((cfg['sigma'], cfg['eval_interval']), (1e-4, 1000))
                self.assertEqual(path, args.output/'mezo-group-v1'/cfg['arm'])
                rates[cfg['arm']] = (cfg['lr'], cfg['head_lr'])
            self.assertEqual(rates, dict(B=(1e-5, 1e-5), C=(1e-6, 3e-5),
                                         D=(1e-7, 3e-5), E=(1e-6, 1e-4)))

    def test_scaled_gaussian(self):
        _, params = fixture()
        raw = Directions('mezo', 17, 1, 1).sample(params, 1)
        with patch.dict(g2_cifar.SCALES, {0: .75}, clear=True):
            scaled = g2_cifar.ScaledDirections('mezo', 17, .02).sample(params, 1)
        self.assertEqual(scaled.keys(), params.keys())
        for name, z in raw.items():
            factor = .02 if g2_cifar.is_residual(name) else 1.
            if name.startswith('b0.fc1.'):
                factor *= .75
            if name == 'b0.fc2.weight':
                factor /= .75
            torch.testing.assert_close(scaled[name], z*factor)

    @patch.dict(g2_cifar.SCALES, {0: .75}, clear=True)
    @patch('fot_transfer.g2_mezo.emit')
    def test_pilot_resume_matches_continuous(self, _):
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        spec['blocks'][0]['gelu_mu'] = 2.
        base = {k: v.float() for k, v in params.items()}
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(4)
        cfg = dict(meta=dict(residual_scale=.02), device='cpu', head_std=.001, batch_size=4,
                   lr=1e-5, sigma=1e-4, eval_batch=4, steps_per_epoch=6)
        seed = g2_mezo.SEEDS[0]
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            resume = dict(config=cfg, target=2, runs={})
            with patch('fot_transfer.full_zo.forward', wraps=forward) as calls:
                g2_mezo.train_seed(Path(a), resume, spec, base, data, seed)
                self.assertEqual(calls.call_count, 4)
                for i in (0, 2):
                    self.assertIs(calls.call_args_list[i].args[2], calls.call_args_list[i+1].args[2])
            resume['target'] = 7
            direct = dict(config=cfg, target=7, runs={})
            for path, report in ((a, resume), (b, direct)):
                g2_mezo.train_seed(Path(path), report, spec, base, data, seed)
            rows = resume['runs'][str(seed)]
            self.assertEqual(rows[-1], direct['runs'][str(seed)][-1])
            self.assertEqual(rows[-1]['train_samples'], 19)
            self.assertEqual(rows[-1]['queries'], 14)
            self.assertTrue(all(v > 0 for v in rows[-1]['delta_l2'].values()))
            states = [torch.load(Path(p)/f'{seed}.pt', weights_only=True) for p in (a, b)]
            torch.testing.assert_close(states[0]['params'], states[1]['params'], atol=0, rtol=0)
