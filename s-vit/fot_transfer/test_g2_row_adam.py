import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from . import g2_mpc as m
from . import g2_row_adam as row
from . import g2_row_probe as probe


class RowAdamTests(unittest.TestCase):
    def test_owner_products_on_changing_batches(self):
        gen = torch.Generator().manual_seed(243)
        for n in (1, 2, 3, 4, 16):
            x = torch.randn(n, 768, generator=gen, dtype=torch.double)
            g = torch.randn(n, 200, generator=gen, dtype=torch.double)/n
            grad = g.T @ F.pad(x, (0, 1), value=1.)
            expected = torch.stack([grad[:, :-1].square().mean(1), grad[:, -1].square()], 1)
            actual = row.contract(row.batch_gram(x), row.owner_products(g))
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(row.row_squares(grad), expected)
        # A diagonal-only proxy would miss the complete cancellation.
        g = torch.tensor([[.5], [-.5]])
        torch.testing.assert_close(row.contract(row.batch_gram(torch.ones(2, 7)), row.owner_products(g)),
                                   torch.zeros(1, 2))

    def test_row_moments_match_pooled_coordinate_moments(self):
        p = m.CONFIG
        opt = row.PlainRowAdam(p)
        h = torch.zeros(5, 9, dtype=torch.double)
        ref = h.clone()
        gen = torch.Generator().manual_seed(12)
        first, second = 0., 0.
        for t in range(1, 8):
            a = torch.randn(h.shape, generator=gen, dtype=h.dtype)
            first = p.beta1*first + (1-p.beta1)*a
            second = p.beta2*second + (1-p.beta2)*a.square()
            v = second/(1-p.beta2**t)
            v[:, :-1] = v[:, :-1].mean(1, keepdim=True)
            ref -= p.lr*(first/(1-p.beta1**t))/(v.sqrt()+p.epsilon)
            h = opt.update(h, a)
            torch.testing.assert_close(h, ref, atol=1e-12, rtol=0)

    def test_cache_replay(self):
        gen = torch.Generator().manual_seed(12)
        data = {}
        for k in probe.SPLITS:
            x = torch.randn(5, 7, generator=gen)
            data[k] = probe.Cached(x if k == 'val' else F.pad(x, (0, 1), value=1.), torch.arange(5))
        rows = []
        probe.train(data, 10, 'cpu', m.SEED, 2, rows.append)
        self.assertEqual(rows[0]['row'], rows[0]['coordinate'])
        self.assertEqual((rows[-1]['steps'], rows[-1]['samples']), (12, 30))
        self.assertNotEqual(rows[-1]['row']['loss'], rows[-1]['coordinate']['loss'])

    def test_three_party_owner_and_direct(self):
        for mode in ('owner-row', 'direct-row'):
            with TemporaryDirectory() as td:
                args = SimpleNamespace(mode='fixture', batch_size=4, encode_batch=2,
                                       device='cpu', output=Path(td), steps=2, warmup=1, adam_mode=mode)
                mp.spawn(m.worker, args=((Path(td)/'store').as_uri(), args), nprocs=3, join=True)
                r = json.loads((Path(td)/'report.json').read_text())
                self.assertFalse(r['trusted_head'])
                self.assertEqual(r['second_moment_elements'], 6)
                self.assertEqual(r['decreasing_steps'], 2)
                self.assertLess(r['max_ce_gap'], .001)
                self.assertEqual('feature_bound' in r['setup'], mode == 'owner-row')
