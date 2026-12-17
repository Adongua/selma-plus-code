"""CPU tests without downloading ViT weights or CIFAR data."""
import unittest
import torch

from training.model import fixture, forward, forward_blocks, PlainOps
from hattention.distill_vit21k import objective
from hattention.vit21k import (StudentOps, choose_paths, classify, fit_path, layout,
                              round_q17, shapes, validate)


class TestViT21K(unittest.TestCase):
    def test_layout(self):
        spec = layout([['rsa', 'lsa', 'mixer']*4 for _ in range(12)])
        self.assertTrue(spec['pre_ln_ffn'])
        self.assertEqual(spec['patches'], 196)
        self.assertEqual(shapes()['b11.fc1.weight'], (3072, 768))
        with self.assertRaises(ValueError):
            layout([['rsa'] * 12] * 9)
        with self.assertRaises(ValueError):
            validate(dict(spec, pre_ln_ffn=False), {})

    def test_choice(self):
        errors = [[.1, .3, .4], [.2, .6, .7], [.9, .4, .1], [float('inf'), .2, .3]]
        self.assertEqual(choose_paths(errors, 1), [1, 0, 2, 1])
        self.assertEqual(choose_paths(errors, 0), [1, 1, 2, 1])

    def test_affine(self):
        x = torch.randn(3, 2, 5, 6, dtype=torch.float64)
        slope = torch.tensor([.25, -.75], dtype=x.dtype)
        offset = torch.randn(2, 6, dtype=x.dtype)
        y = x*slope[:, None, None] + offset[:, None]
        err, gain, bias = fit_path(x, y)
        torch.testing.assert_close(gain, slope)
        torch.testing.assert_close(bias, offset)
        self.assertLess(err.max(), 1e-16)

    def test_skip_before_vs_after_norm(self):
        spec, params = fixture()
        for tag in ('qkv', 'proj', 'fc2'):
            for part in ('weight', 'bias'):
                params[f'b0.{tag}.{part}'].zero_()
        x = torch.linspace(-.5, .5, 30, dtype=torch.float64).view(1, 5, 6)
        ops = PlainOps(params)
        before = forward_blocks(dict(spec, pre_ln_ffn=True), ops, x, 0, 1)
        after = forward_blocks(spec, ops, x, 0, 1)
        torch.testing.assert_close(before, x)
        torch.testing.assert_close(after, ops.norm(x, 'b0.norm', 1e-5))
        self.assertFalse(torch.allclose(before, after))

    def test_training_gradient_and_audited_forward(self):
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        for p in params.values():
            p.requires_grad_()
        x = torch.linspace(-.1, .1, 96, dtype=torch.float64).reshape(2, 3, 4, 4)
        ops = StudentOps(params)
        logits, cls = classify(spec, ops, x)
        loss, _ = objective(logits, cls, torch.tensor([0, 1]), logits.detach()+.25,
                            torch.zeros_like(cls), 2.)
        (loss + ops.range_penalty()).backward()
        for p in params.values():
            self.assertTrue(torch.isfinite(p.grad).all())
        obs = StudentOps(params, audit=True)
        logits_audit, _ = classify(spec, obs, x)
        ref = forward(spec, PlainOps(params), x, x.new_zeros(4, 6))
        torch.testing.assert_close(logits_audit, ref)
        torch.testing.assert_close(logits, ref)
        self.assertEqual(obs.report()['failures'], [])
        obs.check(torch.tensor([-13.]), 12, 'b0.gelu_input')
        obs.observe('b0.rsa.denominator', torch.tensor([.0001]), .0005, 2048)
        self.assertEqual(set(obs.report()['failures']), {'b0.gelu_input', 'b0.rsa.denominator'})

    def test_q17_snap(self):
        x = torch.tensor([-.75, -.25, .25, .75], dtype=torch.float64)/131072
        self.assertEqual((round_q17(x)*131072).tolist(), [-1, 0, 0, 1])


if __name__ == '__main__':
    unittest.main()
