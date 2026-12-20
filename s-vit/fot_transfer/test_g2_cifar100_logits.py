"""Independent numerical checks of the logit estimator, controls and checkpoints."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import g2_cifar100_logits as fx
from .epoch_compare import epoch_batches


def fixture():
    g = torch.Generator().manual_seed(321)
    data = {k: fx.mq.Cached(torch.randn(5, 7, generator=g), torch.arange(5)) for k in fx.SPLITS}
    for k in fx.SPLITS[:-1]:
        data[k].x = F.pad(data[k].x, (0, 1), value=1.)
    cfg = dict(device='cpu', seeds=list(fx.SEEDS), epochs=2, head_std=.001, smoke=False,
               steps_per_epoch=6, samples_per_epoch=15, sigma=fx.SIGMA, batch_size=4,
               meta={}, features={}, official_test_read=False)
    return cfg, data


class LogitsTests(unittest.TestCase):
    def test_independent_differences_and_autograd(self):
        g = torch.Generator().manual_seed(371)
        for b in (1, 2, 4):
            x = torch.randn(b, 7, generator=g, dtype=torch.float64)
            x[:, -1] = 1.
            y = torch.arange(b) % 3
            u = torch.randn(64, b, 3, generator=g, dtype=x.dtype)
            heads = torch.randn(8, 3, 7, generator=g, dtype=x.dtype)
            actual = fx.gradients(heads, x, y, u, fx.plan('cpu'))
            for i, q in enumerate(fx.QS):
                est = torch.zeros_like(heads[i])
                for j in range(b):
                    logits = heads[i] @ x[j]
                    for z in u[:q, j]:
                        plus = F.cross_entropy(logits+fx.SIGMA*z, y[j])
                        minus = F.cross_entropy(logits-fx.SIGMA*z, y[j])
                        est += (plus-minus)*torch.outer(z, x[j])/(2*fx.SIGMA*b*q)
                torch.testing.assert_close(actual[i], est, rtol=0, atol=1e-11)
            for i in (-2, -1):
                h = heads[i].clone().requires_grad_()
                F.cross_entropy(F.linear(x, h), y).backward()
                torch.testing.assert_close(actual[i], h.grad, rtol=0, atol=1e-14)

    def test_exact_controls_against_full_training_loop(self):
        cfg, data = fixture()
        seed = fx.SEEDS[0]
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            fx.train_seed(Path(td), dict(config=cfg, runs={}), data, data['val'], seed)
            initial = torch.load(Path(td)/f'{seed}-epoch-0.pt', weights_only=True)['heads']
            last = torch.load(Path(td)/f'{seed}-epoch-2.pt', weights_only=True)['heads']
            self.assertTrue(torch.equal(initial, initial[0].expand_as(initial)))
            for i, method, rate in [(-1, torch.optim.Adam, .001), (-2, torch.optim.SGD, .003)]:
                h = initial[i].clone().requires_grad_()
                optimizer = method([h], lr=rate)
                for epoch in (1, 2):
                    for _, x, y in epoch_batches(data, epoch, fx.BS, seed):
                        optimizer.zero_grad()
                        F.cross_entropy(F.linear(x, h), y).backward()
                        optimizer.step()
                torch.testing.assert_close(last[i], h, rtol=1e-5, atol=1e-7)

    def test_resume_and_counters(self):
        cfg, data = fixture()
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            fx.panel(root, cfg, data, {})
            path = root/'report.json'
            r = json.loads(path.read_text())
            self.assertEqual(r['status'], 'completed')
            self.assertEqual(len(r['runs']), 3)
            seed = str(fx.SEEDS[1])
            end = r['runs'][seed].pop()
            self.assertEqual((end['step'], end['samples']), (12, 30))
            for name, q in zip(fx.NAMES, (*fx.QS, 0, 0)):
                self.assertEqual(end['scores'][name]['head_forwards'], 12)
                self.assertEqual(end['scores'][name]['local_loss_queries'], q*24)
            expected = torch.load(root/end['file'], weights_only=True)
            r['status'] = 'running'
            path.write_text(json.dumps(r))
            with patch.object(fx, 'gradients', wraps=fx.gradients) as calls:
                fx.panel(root, cfg, data, {})
                self.assertEqual(calls.call_count, 6)
            actual = torch.load(root/end['file'], weights_only=True)
            torch.testing.assert_close(actual['heads'], expected['heads'], rtol=0, atol=0)
            torch.testing.assert_close(actual['adam'], expected['adam'], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                fx.panel(root, dict(cfg, head_std=.1), data, {})
            r['runs'][seed][-1]['sha256'] = 'changed'
            path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                fx.panel(root, cfg, data, {})

    def test_reference_rejects_mismatched_features_or_budget(self):
        cfg, _ = fixture()
        old = dict(cfg, format='g2_cifar100_lr_length_v1', rates={'E': [.0003, .9]})
        rows = [dict(epoch=i, step=i*6, loss_queries=i*6*128, top1=.5) for i in range(1, 21)]
        report = dict(status='completed', config=old, runs={str(s): {'E64': rows} for s in fx.SEEDS})
        with TemporaryDirectory() as td:
            path = Path(td)/'report.json'
            path.write_text(json.dumps(report))
            self.assertEqual(fx.reference(path, cfg), {'5': [.5]*3, '20': [.5]*3})
            with self.assertRaises(ValueError):
                fx.reference(path, dict(cfg, features={'val': 'changed'}))
            rows[-1]['loss_queries'] += 1
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                fx.reference(path, cfg)
