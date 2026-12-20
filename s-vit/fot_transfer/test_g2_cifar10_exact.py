"""CPU regression tests for the CIFAR-10 exact gradient replay."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from . import g2_cifar10_exact as fx
from . import g2_cifar100_diagnose as diag


class ExactAdamTests(unittest.TestCase):
    def test_parity_and_resume(self):
        gen = torch.Generator().manual_seed(71)
        seed = fx.SEEDS[0]
        raw = {k: fx.Cached(torch.randn(n, 7, generator=gen), torch.randint(10, (n,), generator=gen))
               for k, n in zip(fx.SPLITS, [6, 5, 5, 20])}
        expected = diag.fit(raw, dict(classes=10, dim=7), 'A', seed, 5, lambda **kw: None)
        for k in fx.SPLITS[:-1]:
            raw[k].x = F.pad(raw[k].x, (0, 1), value=1.)
        cfg = dict(device='cpu', head_std=.001, lr=.001, epochs=5, steps_per_epoch=6,
                   samples_per_epoch=16, seeds=[seed])
        report = dict(config=cfg, runs={}, features={}, status='running')
        with TemporaryDirectory() as td:
            root = Path(td)
            def run():
                fx.train_seed(root, report, raw, seed, lambda **kw: None)
            run()
            rows = report['runs'][str(seed)]
            self.assertEqual(len(rows), 6)
            for row, target in zip(rows, expected):
                self.assertEqual(row['correct'], target['correct'])
                self.assertAlmostEqual(row['loss'], target['loss'], places=5)
            final = torch.load(root/rows[-1]['file'], weights_only=True)
            del rows[3:]
            run()
            again = torch.load(root/rows[-1]['file'], weights_only=True)
            for key in ('head', 'adam'):
                torch.testing.assert_close(final[key], again[key], rtol=0, atol=0)
            self.assertIn('| 5 | 30 | 80 |', fx.summary(report))
            rows.pop()
            rows[-1]['sha256'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'Changed checkpoint'):
                run()

    def test_cache_excludes_public_and_test(self):
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            a = SimpleNamespace(output=Path(td), device='cpu', eval_batch=16, stage='exact-adam-smoke')
            class Split(SimpleNamespace):
                def __len__(self):
                    return len(self.indices)
            def source(*args):
                data = {k: Split(indices=tuple(range(8)), labels=np.arange(8))
                        for k in fx.SPLITS}
                return dict(dim=7), {}, data, {'smoke': True}
            def extract(d, *args):
                x = torch.ones(len(d.indices), 7)
                return x, torch.arange(len(x)), dict(failures=[])
            with patch.object(fx, 'prepare', side_effect=source), patch.object(diag, 'extract', side_effect=extract) as calls:
                fx.run(a)
                self.assertEqual(calls.call_count, 4)
                path = a.output/'exact-adam-smoke-v1'/'report.json'
                r = json.loads(path.read_text())
                self.assertEqual(r['status'], 'smoke_only')
                self.assertEqual(r['runs'][str(fx.SEEDS[0])][-1]['train_samples'], 15)
                self.assertFalse((a.output/'exact-adam-v1').exists())
                r.update(status='running', runs={})
                path.write_text(json.dumps(r))
                fx.run(a)
                self.assertEqual(calls.call_count, 4)
