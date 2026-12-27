"""CPU checks for the G2 LoRA baseline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from hattention.vit21k import StudentOps, classify
from training.model import fixture
from . import g2_lora as lora
from .test_g2_mezo import MiniImages


class LoRATests(unittest.TestCase):
    def setUp(self):
        self.spec, params = fixture()
        self.spec['pre_ln_ffn'] = True
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.base = {k: v.float() for k, v in params.items()}
        self.cfg = dict(device='cpu', meta=dict(smoke=False), rank=2, alpha=3.,
                        lr=1e-4, head_lr=1e-3, batch_size=4, eval_batch=4, steps_per_epoch=6)
        self.seed = lora.SEEDS[0]

    def test_zero_start_and_qv_only_training(self):
        params = lora.initialize_trainable(self.spec, self.cfg, self.seed)
        ops = lora.LoRAOps(self.base, params, self.cfg)
        images = MiniImages(8)
        x, y = images.x, images.y
        base = {k: v.clone() for k, v in self.base.items()}
        head = {k: v.detach().clone() for k, v in params.items() if k.startswith('head.')}
        plain = StudentOps({**base, **head})
        torch.testing.assert_close(classify(self.spec, ops, x)[0], classify(self.spec, plain, x)[0],
                                   rtol=0, atol=0)
        optimizer = lora.adam(params, self.cfg)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(classify(self.spec, ops, x)[0], y).backward()
            optimizer.step()
        self.assertFalse(ops.penalties)
        torch.testing.assert_close(base, self.base, atol=0, rtol=0)
        self.assertTrue(all(v.grad is None for v in self.base.values()))
        for key, value in params.items():
            self.assertGreater(value.grad.norm().item(), 0, key)
        self.assertFalse(torch.equal(head['head.weight'], params['head.weight']))
        q, k, v = base['b0.qkv.weight'].chunk(3)

        def delta(part):
            return (params[f'b0.{part}.B'] @ params[f'b0.{part}.A'])*1.5

        merged = torch.cat((q+delta('q'), k, v+delta('v')))
        tokens = x.reshape(len(x), -1, self.spec['dim'])
        expected = F.linear(tokens, merged, base['b0.qkv.bias'])
        actual = ops.linear(tokens, 'b0.qkv')
        torch.testing.assert_close(actual, expected)

    @patch('fot_transfer.g2_lora.emit')
    def test_resume_preserves_batch_order_and_adam(self, _):
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(3)
        with TemporaryDirectory() as tmp:
            direct, resumed = Path(tmp)/'direct', Path(tmp)/'resumed'
            direct.mkdir()
            resumed.mkdir()
            report = dict(config=self.cfg, target=2, runs={})
            lora.train_seed(resumed, report, self.spec, self.base, data, self.seed)
            report['target'] = 7
            for root, run in [(resumed, report), (direct, dict(config=self.cfg, target=7, runs={}))]:
                lora.train_seed(root, run, self.spec, self.base, data, self.seed)
            a, b = [torch.load(p/f'{self.seed}.pt', weights_only=True) for p in (direct, resumed)]
            self.assertEqual(a['rows'][-1], b['rows'][-1])
            self.assertEqual(a['rows'][-1]['train_samples'], 19)
            torch.testing.assert_close(a['trainable'], b['trainable'], rtol=0, atol=0)
            torch.testing.assert_close(a['adam']['state'], b['adam']['state'], rtol=0, atol=0)
            report['config'] = dict(self.cfg, lr=.1)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                lora.train_seed(resumed, report, self.spec, self.base, data, self.seed)

    def test_mezo_two_symmetric_queries_and_joint_sgd(self):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        trainable = lora.initialize_trainable(self.spec, cfg, self.seed)
        center = {k: v.detach().clone() for k, v in trainable.items()}
        frozen = {k: v.clone() for k, v in self.base.items()}
        images = MiniImages(8)
        sampler = lora.Directions('mezo', self.seed, 1, 1)
        z = sampler.sample(center, 1)
        losses = []

        def observe(spec, ops, x):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(x, images.x)
            sign = 1 if not losses else -1
            for k, v in center.items():
                torch.testing.assert_close(ops.params[k], v+sign*cfg['sigma']*z[k])
            logits, cls = classify(spec, ops, x)
            losses.append(F.cross_entropy(logits, images.y).item())
            return logits, cls

        with patch.object(lora, 'classify', side_effect=observe):
            stats = lora.mezo_step(self.spec, self.base, trainable, cfg, sampler, 1, images.x, images.y)
        self.assertEqual(len(losses), 2)
        self.assertEqual([stats['plus'], stats['minus']], losses)
        coefficient = (losses[0]-losses[1])/(2*cfg['sigma'])
        self.assertNotEqual(coefficient, 0.)
        for k, v in center.items():
            lr = cfg['head_lr'] if k.startswith('head.') else cfg['lr']
            torch.testing.assert_close(trainable[k], v-lr*coefficient*z[k], rtol=1e-5, atol=1e-9)
            self.assertFalse(torch.equal(trainable[k], v), k)
        torch.testing.assert_close(self.base, frozen, atol=0, rtol=0)

    def test_mezo_failed_second_query_keeps_center(self):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        sampler = lora.Directions('mezo', self.seed, 1, 1)
        params = lora.initialize_trainable(self.spec, cfg, self.seed)
        center = {k: v.detach().clone() for k, v in params.items()}
        images = MiniImages(5)
        with patch.object(lora, 'classify', side_effect=[(torch.zeros(5, 3), None),
                                                        (torch.full((5, 3), float('nan')), None)]):
            with self.assertRaisesRegex(ArithmeticError, 'coefficient'):
                lora.mezo_step(self.spec, self.base, params, cfg, sampler, 1, images.x, images.y)
        torch.testing.assert_close(params, center, atol=0, rtol=0)

    @patch('fot_transfer.g2_lora.emit')
    @patch('fot_transfer.g2_lora.adam', side_effect=AssertionError('unexpected Adam'))
    def test_mezo_resume_across_epoch(self, *_):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(3)
        with TemporaryDirectory() as tmp:
            results = []
            for targets in ((2, 7), (7,)):
                root = Path(tmp)/str(targets[0])
                root.mkdir()
                report = dict(config=cfg, runs={})
                for target in targets:
                    report['target'] = target
                    lora.train_seed(root, report, self.spec, self.base, data, self.seed)
                state = torch.load(root/f'{self.seed}.pt', weights_only=True)
                self.assertNotIn('adam', state)
                self.assertEqual(state['rows'][-1]['queries'], 14)
                self.assertEqual(state['rows'][-1]['train_samples'], 19)
                results.append(state)
            self.assertEqual(results[0]['rows'][-1], results[1]['rows'][-1])
            torch.testing.assert_close(results[0]['trainable'], results[1]['trainable'], rtol=0, atol=0)
            report['config'] = dict(cfg, sigma=.002)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                lora.train_seed(root, report, self.spec, self.base, data, self.seed)
