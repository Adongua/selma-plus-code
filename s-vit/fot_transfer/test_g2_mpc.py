"""CPU checks of fixed-batch references, accounting and the public 3PC path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from . import g2_mpc as m


class G2MPCTests(unittest.TestCase):
    def test_fixed_batch_against_autograd(self):
        g = torch.Generator().manual_seed(3)
        for c in (10, 100, 200):
            x = torch.randn(4, 7, generator=g, dtype=torch.double)
            y = torch.tensor([0, 2, 2, c-1])
            h = torch.randn(c, 8, generator=g, dtype=torch.double, requires_grad=True)
            for eps in (.01, 1e-8):
                w = h.detach().clone().requires_grad_()
                optim = torch.optim.Adam([w], lr=.001, eps=eps)
                expected = []
                for _ in range(4):
                    loss = F.cross_entropy(F.linear(x, w[:, :-1], w[:, -1]), y)
                    expected.append(loss.item())
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
                with torch.no_grad():
                    actual = m.plain_curve(x, y, h, 3, eps)
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)

    def test_totals_are_rankwise(self):
        def cost(t):
            return dict(wall_seconds=t, online_estimate_seconds=t-.25,
                        crypten_total_bytes=20, crypten_preprocessing_bytes=4,
                        ring_total_bytes=8, ring_preprocessing_bytes=1)
        ranks = [dict(forward=cost(t), optimizer=cost(5-t)) for t in (1, 2, 4)]
        def gather(output, _):
            output[:] = ranks
        with patch.object(m.dist, 'all_gather_object', side_effect=gather):
            result = m.gather(ranks[0])
        self.assertEqual(result['total'], dict(wall_s=5, online_est_s=4.5,
                                              total_bytes=108, online_est_bytes=90))

    def test_three_party_fixture(self):
        with TemporaryDirectory() as td:
            args = SimpleNamespace(mode='fixture', batch_size=4, encode_batch=2,
                                   device='cpu', output=Path(td), steps=2, warmup=1)
            mp.spawn(m.worker, args=((Path(td)/'store').as_uri(), args), nprocs=3, join=True)
            r = json.loads((Path(td)/'report.json').read_text())
            self.assertEqual(r['status'], 'completed')
            self.assertEqual(r['decreasing_steps'], 2)
            self.assertLess(r['max_ce_gap'], .001)
            self.assertEqual(r['mean_step'], r['steps'][1])
            self.assertGreater(r['setup']['backbone_and_input']['total_bytes'], 0)
            self.assertGreater(r['mean_step']['optimizer']['total_bytes'], 0)
            self.assertIn('plain ε=1e-8', m.summary(r))
