"""Offline checks of plaintext feature transfer and two-query backbone updates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from hattention.vit21k import (CIFAR_G2_FORMAT, IMAGENET_FORMAT, StudentOps, classify,
                              layout, load_student, shapes)
from training.model import fixture, forward
from . import g2_cifar as transfer
from .full_zo import Directions, update


class TransferTests(unittest.TestCase):
    def test_cifar_pilot_and_full_budgets(self):
        for dataset, pilot_steps in [('cifar10', 1200), ('cifar100', 10002)]:
            for smoke, pilot, steps in [(True, False, 2), (False, True, pilot_steps),
                                        (False, False, 50010)]:
                self.assertEqual(transfer.transfer_steps(10002, dataset=dataset,
                                                         smoke=smoke, pilot=pilot), steps)

    def test_transfer_preserves_routes_and_discards_imagenet_head(self):
        paths = [['rsa', 'lsa', 'mixer'] * 4 for _ in range(12)]
        src = dict(dataset='ImageNet-1K', settings=dict(smoke=True),
                   checkpoint_sha256=transfer.CHECKPOINT_SHA256,
                   comparison=dict(mode='feature', frozen_head=True))
        params = {k: torch.ones(1).expand(shape) for k, shape in shapes(1000).items()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(dict(source=src, spec=layout(paths, 1000), params=params, epoch=2,
                            format=IMAGENET_FORMAT), root / 'best.pt')
            report = dict(status='completed', source=src, calibration=dict(residual_scale=.02),
                          selected=dict(epoch=2))
            (root / 'distill.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'smoke'):
                transfer.load_source(root, False)
            spec, weights, meta = transfer.load_source(root, True)
            self.assertEqual([b['paths'] for b in spec['blocks']], paths)
            self.assertEqual(spec['source'], CIFAR_G2_FORMAT)
            c100, w100, m100 = transfer.load_source(root, True, classes=100)
            self.assertEqual(c100['classes'], 100)
            self.assertEqual(w100['head.weight'].shape, (100, 768))
            self.assertEqual(w100['head.bias'].shape, (100,))
            self.assertNotEqual(m100['backbone'], meta['backbone'])
            self.assertEqual(c100['blocks'], spec['blocks'])
            tiny, w200, m200 = transfer.load_source(root, True, classes=200)
            self.assertEqual(tiny['blocks'], spec['blocks'])
            self.assertNotEqual(m200['backbone'], m100['backbone'])
            self.assertEqual(w200['head.weight'].shape, (200, 768))
            self.assertEqual(w200['head.bias'].shape, (200,))
            with self.assertRaisesRegex(ValueError, 'unsupported'):
                layout(paths, 200)
            self.assertEqual(meta['gelu_mu'][0], meta['gelu_mu'][1]*.75)
            self.assertEqual(meta['gelu_mu'][-1], meta['gelu_mu'][0])
            self.assertEqual(tuple(weights['head.weight'].shape), (10, 768))
            self.assertFalse(weights['head.weight'].any() or weights['head.bias'].any())
            torch.save(dict(spec=spec, params=weights, format=CIFAR_G2_FORMAT), root / 'test.pt')
            restored, _ = load_student(root / 'test.pt', dtype=torch.float32)
            self.assertEqual(spec, restored)
            src['comparison']['mode'] = 'supervised'
            (root / 'distill.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'feature'):
                transfer.load_source(root, True)

    def test_two_queries_and_classifier_parity(self):
        spec, params = fixture()
        spec['pre_ln_ffn'] = True
        spec['blocks'][0]['gelu_mu'] = 2.
        x = torch.linspace(-.5, .5, 96, dtype=torch.float64).reshape(2, 3, 4, 4)
        y = torch.tensor([0, 2])
        zero = x.new_zeros(4, 6)
        ops = StudentOps(params)
        logits, cls = classify(spec, ops, x)
        torch.testing.assert_close(forward(spec, ops, x, zero), logits)
        self.assertAlmostEqual(transfer.metrics(params, (cls, y))['loss'],
                               float(torch.nn.functional.cross_entropy(logits, y)))
        sampler = transfer.ScaledLOZO(123, .02)
        with patch.dict(transfer.SCALES, {0: .75}, clear=True):
            raw = Directions('lozo', 123, 4, 100).sample(params, 1)
            scaled = sampler.sample(params, 1)
            for key, scale in [('b0.fc1.weight', .75), ('b0.fc2.weight', .02/.75),
                               ('b0.fc2.bias', .02), ('cls', .02), ('head.weight', 1)]:
                torch.testing.assert_close(scaled[key], raw[key]*scale)
            with patch('fot_transfer.full_zo.forward', wraps=forward) as call:
                update(spec, ops, x, y, zero, sampler, 1, 1e-4, 1e-7)
                self.assertEqual(call.call_count, 2)
                self.assertTrue(all(args.args[2] is x for args in call.call_args_list))
        self.assertTrue(all(d > 0 for d in transfer.delta_norms(ops.params, params).values()))

    def test_cache_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(student_sha256='a', split_sha256='b')
            torch.save(dict(meta=meta), root / 'probe.pt')
            transfer.write_json(root / 'probe.json', dict(meta=meta, sha256=transfer.digest(root / 'probe.pt')))
            self.assertEqual(transfer.cached_probe(root, meta)['meta'], meta)
            with self.assertRaises(ValueError):
                transfer.cached_probe(root, dict(meta, student_sha256='c'))
            (root / 'probe.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                transfer.cached_probe(root, meta)
