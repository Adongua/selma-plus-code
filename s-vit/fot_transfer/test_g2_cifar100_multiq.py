"""Numerical and restart checks for the cached CIFAR-100 direction sweep."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import g2_cifar100_multiq as mq


class MultiQTests(unittest.TestCase):
    def test_against_explicit_two_sided_losses(self):
        g = torch.Generator().manual_seed(932)
        for b in (1, 2, 4):
            x = torch.randn(b, 8, generator=g, dtype=torch.float64)
            x[:, -1] = 1.
            y = torch.arange(b) % 3
            qs = [1, 4, 16, 64]
            z = torch.randn(64, 3, 8, generator=g, dtype=x.dtype)
            heads = torch.randn(len(qs), 3, 8, generator=g, dtype=x.dtype)
            expected = heads.clone()
            for i, q in enumerate(qs):
                for direction in z[:q]:
                    losses = [F.cross_entropy(F.linear(x, heads[i]+s*mq.SIGMA*direction), y)
                              for s in (1, -1)]
                    expected[i] -= mq.LR*(losses[0]-losses[1])/(2*mq.SIGMA*q)*direction
            mq.update(heads, z, x, y, mq.pairs(qs, 'cpu'))
            torch.testing.assert_close(heads, expected, rtol=0, atol=1e-12)

    def test_selection(self):
        scores = {q: dict(top1=.5, loss=2.) for q in mq.QS}
        scores[16]['loss'] = 1.
        self.assertEqual(mq.select(scores), [1, 16])
        scores[32]['top1'], scores[64]['top1'] = .7, .74
        self.assertEqual(mq.select(scores), [1, 32, 64])

    def test_resume_and_queries(self):
        g = torch.Generator().manual_seed(41)
        data = {k: mq.Cached(torch.randn(5, 8, generator=g), torch.arange(5))
                for k in mq.SPLITS}
        for k in mq.SPLITS[:-1]:
            data[k].x[:, -1] = 1.
        data['val'].x = data['val'].x[:, :-1]
        cfg = dict(device='cpu', seeds=list(mq.SEEDS), epochs=2, smoke=False, references={})
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            mq.panel(root, data, cfg)
            path = root/'report.json'
            first = json.loads(path.read_text())
            self.assertEqual(first['status'], 'completed')
            self.assertEqual(len(first['runs']), 3)
            for rows in first['runs'].values():
                row = rows[-1]
                self.assertEqual((row['step'], row['samples']), (12, 30))
                for q, result in row['scores'].items():
                    self.assertEqual(result['loss_queries'], 24*int(q))
            seed = str(mq.SEEDS[0])
            first['runs'][seed].pop()
            first['status'] = 'running'
            expected = torch.load(root/f'{seed}-epoch-2.pt', weights_only=True)['heads']
            path.write_text(json.dumps(first))
            with patch.object(mq, 'update', wraps=mq.update) as call:
                mq.panel(root, data, cfg)
            self.assertEqual(call.call_count, 6)
            actual = torch.load(root/f'{seed}-epoch-2.pt', weights_only=True)['heads']
            self.assertTrue(torch.equal(actual, expected))
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                mq.panel(root, data, dict(cfg, epochs=3))
