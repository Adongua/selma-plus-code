"""Check paired rates, previous checkpoints, exact continuation and budget counts."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import g2_cifar100_length as fx
from . import g2_cifar100_multiq as mq
from . import g2_cifar100_optim as opt


def fixture():
    gen = torch.Generator().manual_seed(42)
    data = {k: mq.Cached(torch.randn(5, 8, generator=gen), torch.arange(5)) for k in mq.SPLITS}
    for k in mq.SPLITS[:-1]:
        data[k].x[:, -1] = 1.
    data['val'].x = data['val'].x[:, :-1]
    return data


class LengthTests(unittest.TestCase):
    def test_fixed_epoch_selection_excludes_different_width(self):
        runs = {s: {k: [dict(correct=10, loss=1.) for _ in range(6)] for k in fx.SCREEN}
                for s in ('1', '2', '3')}
        runs['1']['B64'][4]['correct'] = 100
        runs['1']['F32'][5]['correct'] = 100
        runs['1']['E32'][4]['loss'] = .9
        self.assertEqual(fx.select(runs), 'E')
        runs['2']['A32'][4]['correct'] = 11
        self.assertEqual(fx.select(runs), 'A')

    def test_real_legacy_formats_and_momentum_resume(self):
        data = fixture()
        seed = mq.SEEDS[0]
        cfg = dict(device='cpu', steps_per_epoch=6, samples_per_epoch=15, epochs=5)
        val = data['val']
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            base = Path(td)
            root = base/'new'
            root.mkdir()
            for name, qs in [('first', mq.QS), ('later', [1, 64])]:
                folder = base/name
                folder.mkdir()
                sweep = folder/'multiq-v1'
                optim = folder/'optim-v1'
                sweep.mkdir()
                optim.mkdir()
                ref = dict(config=cfg, runs={})
                mq.train_seed(sweep, ref, data, seed, qs)
                reuse = {f'sgd{q}': {} for q in qs}
                old = dict(config=cfg, runs={}, baseline={str(seed): reuse})
                opt.train(optim, old, data, val, opt.train_mean(data), seed)
                prior = fx.import_seed(folder, root, {'multiq-v1': ref, 'optim-v1': old},
                                       cfg, seed)
                report = dict(config=cfg, runs={str(seed): {}})
                with patch.object(fx, 'restore', wraps=fx.restore) as load:
                    fx.advance(root, report, data, val, seed, ['B16', 'B32'], 6, 'scratch')
                    self.assertFalse(load.called)
                keys = ['B16', 'B32']
                expected = fx.restore(root, cfg, seed, report['runs'][str(seed)], keys, 6)
                report['runs'][str(seed)] = prior
                fx.advance(root, report, data, val, seed, keys, 6, 'extended')
                actual = fx.restore(root, cfg, seed, report['runs'][str(seed)], keys, 6)
                for want, got in zip(expected, actual):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_full_panel_restarts_from_epoch_and_keeps_equal_budgets(self):
        cfg = dict(device='cpu', smoke=True, seeds=[mq.SEEDS[0]], steps_per_epoch=6,
                   samples_per_epoch=15)
        data = fixture()
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            fx.panel(root, cfg, data)
            path = root/'report.json'
            report = json.loads(path.read_text())
            chosen = report['selected']
            rows = report['runs'][str(mq.SEEDS[0])]
            for q in fx.WIDTHS:
                self.assertEqual(rows[chosen+str(q)][320//q-1]['loss_queries'], 3840)
            expected = {key: r[-1]['loss'] for key, r in rows.items()}
            for q in fx.WIDTHS:
                rows[chosen+str(q)].pop()
            report['status'] = 'running'
            path.write_text(json.dumps(report))
            with patch.object(mq, 'slopes', wraps=mq.slopes) as calls:
                fx.panel(root, cfg, data)
                self.assertEqual(calls.call_count, 6)
            result = json.loads(path.read_text())['runs'][str(mq.SEEDS[0])]
            self.assertEqual(expected, {key: r[-1]['loss'] for key, r in result.items()})
