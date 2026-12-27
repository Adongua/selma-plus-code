"""CPU checks for full-model two-sided updates and pilot continuation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.model import fixture, forward
from . import g2_cifar, g2_mezo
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
