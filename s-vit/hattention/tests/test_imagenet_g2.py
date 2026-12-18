"""Regression tests for offline G2 conversion and paired range checks."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hattention.distill_imagenet import evaluate
from hattention.rescale_imagenet import convert, rescale_ffn
from hattention.vit21k import IMAGENET_G2_FORMAT, StudentOps, layout, shapes, validate
from sgelu.sgelu import MU0, g2
from training.model import fixture, forward, PlainOps


class G2ConversionTests(unittest.TestCase):
    def test_extremes_and_compensation(self):
        z = torch.tensor([-13.65581, -13.15475, -1., 0., 1., 12.22887], dtype=torch.float64)
        self.assertLess(float((z*.75).abs().max()), 12.)
        torch.testing.assert_close(g2(z*.75, MU0*.75)/.75, g2(z), atol=1e-13, rtol=0)
        self.assertGreater(float((g2(z*.75)/.75 - g2(z)).abs().max()), .01)

    def test_layout_and_immutable_parameters(self):
        spec = layout([['rsa', 'lsa', 'mixer']*4 for _ in range(12)], 1000)
        # Use expanded views for the large, untouched tensors.
        params = {k: torch.ones(1).expand(shape) for k, shape in shapes(1000).items()}
        scaled, weights = convert(spec, params)
        self.assertEqual(scaled['source'], IMAGENET_G2_FORMAT)
        self.assertTrue(all('gelu_mu' not in b for b in spec['blocks']))
        for i, b in enumerate(scaled['blocks']):
            scale = .75 if i in (0, 11) else 1.
            self.assertEqual(b['gelu_mu'], MU0*scale)
            self.assertAlmostEqual(float(weights[f'b{i}.fc1.weight'][0, 0]), scale)
            self.assertAlmostEqual(float(weights[f'b{i}.fc1.bias'][0]), scale)
            self.assertAlmostEqual(float(weights[f'b{i}.fc2.weight'][0, 0]), 1/scale)
            self.assertIs(weights[f'b{i}.fc2.bias'], params[f'b{i}.fc2.bias'])
            self.assertEqual(float(params[f'b{i}.fc1.bias'][0]), 1.)
        with self.assertRaisesRegex(ValueError, 'unscaled'):
            convert(scaled, weights)
        for value in (.0, float('nan'), 4.1, None):
            broken = deepcopy(scaled)
            broken['blocks'][0]['gelu_mu'] = value
            with self.assertRaises(ValueError):
                validate(broken, weights)
        params['b11.fc2.weight'] = torch.full((1,), 50.).expand(shapes(1000)['b11.fc2.weight'])
        with self.assertRaisesRegex(ArithmeticError, 'b11.fc2.weight'):
            convert(spec, params)

    def test_real_block_and_paired_report(self):
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        x = torch.linspace(-.5, .5, 96, dtype=torch.float64).reshape(2, 3, 4, 4)
        prompt = x.new_zeros((4, 6))
        # Inject a real range failure while preserving the other range checks.
        params['b0.fc1.weight'][0].zero_()
        params['b0.fc1.bias'][0] = -13.65581
        scaled = deepcopy(spec)
        scaled['blocks'][0]['gelu_mu'] = MU0*.75
        weights = rescale_ffn(params, {0: .75})
        with self.assertRaisesRegex(ArithmeticError, 'gelu_input'):
            forward(spec, PlainOps(params), x, prompt)
        target = forward(spec, StudentOps(params, audit=True), x, prompt)
        torch.testing.assert_close(forward(scaled, PlainOps(weights), x, prompt), target,
                                   atol=1e-12, rtol=0)
        batch = (x, torch.tensor([0, 2]), torch.arange(2))
        with patch('hattention.distill_imagenet.batches', return_value=[batch]), \
                patch('hattention.distill_imagenet.progress'):
            result = evaluate(SimpleNamespace(device='cpu'), scaled, weights, [0, 1],
                              reference=(spec, params))
        self.assertEqual(result['failures'], [])
        self.assertAlmostEqual(result['sites']['b0.gelu_input'][0], -13.65581*.75)
        self.assertEqual(result['vs_original']['changed_predictions'], 0)
        self.assertLess(result['vs_original']['max_abs_logit_error'], 1e-12)

    def test_rsa_margin_retained(self):
        ops = StudentOps({}, audit=True)
        x = torch.ones(1, 1, 100, 1, dtype=torch.float64)
        ops.check(x, 16, 'b0.q')
        ops.attention(.52*x, -x, x, {'paths': ['rsa']}, {'grid': (1, 99), 'source': IMAGENET_G2_FORMAT})
        self.assertIn('b0.rsa.denominator', ops.report()['failures'])
