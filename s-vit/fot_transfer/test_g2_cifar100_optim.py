"""Verify optimizer math, held-out diagnostics and resuming the paired panel."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import g2_cifar100_optim as opt


class OptimTests(unittest.TestCase):
    def test_against_torch(self):
        g = torch.Generator().manual_seed(7643)
        heads = torch.randn(7, 3, 5, generator=g, dtype=torch.float64)
        ref = heads.clone()
        groups = [ref[:2], ref[2:5], ref[5:]]
        tools = [torch.optim.SGD([groups[0]], lr=1e-4, momentum=.9),
                 torch.optim.Adam([groups[1]], lr=1e-4),
                 torch.optim.SGD([groups[2]], lr=1e-4)]
        state = tuple(torch.zeros_like(h) for h in (heads[:2], heads[2:5], heads[2:5]))
        for step in range(1, 13):
            z = torch.randn(64, 3, 5, generator=g, dtype=heads.dtype)
            coeff = torch.randn(7, 64, generator=g, dtype=heads.dtype)
            grad = (coeff @ z.flatten(1)).view_as(heads)
            for p, optimizer, delta in zip(groups, tools, grad.split([2, 3, 2])):
                p.grad = delta
                optimizer.step()
            opt.apply_update(heads, state, coeff, z, step)
            torch.testing.assert_close(heads, ref, rtol=0, atol=1e-12)

    def test_center_and_margin(self):
        data = {k: opt.Cached(torch.tensor([[v, 1.]]), torch.tensor([0]))
                for k, v in zip(opt.SPLITS, (1., 2., 3., 99.))}
        mean = opt.train_mean(data)
        self.assertEqual(mean.item(), 2.)
        val = opt.Cached(torch.tensor([[1.], [3.]]), torch.tensor([1, 0]))
        head = torch.tensor([[1., 4.], [-1., 0.]])
        stats = opt.diagnose(head, val, mean)
        self.assertEqual(stats['raw']['top1'], .5)
        self.assertEqual(stats['centered_no_bias']['top1'], 1.)
        self.assertEqual(stats['mean_margin'], 2.)
        self.assertEqual(stats['centered']['loss'],
                         float(F.cross_entropy((val.x-mean) @ head[:, :-1].T+head[:, -1], val.y)))

    def test_resume_moments_and_paired_controls(self):
        g = torch.Generator().manual_seed(63)
        data = {k: opt.Cached(torch.randn(5, 8, generator=g), torch.arange(5))
                for k in opt.SPLITS}
        for k in opt.SPLITS[:-1]:
            data[k].x[:, -1] = 1.
        data['val'].x = data['val'].x[:, :-1]
        seed = opt.SEEDS[0]
        cfg = dict(device='cpu', seeds=[seed], epochs=2, smoke=True)
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            opt.panel(root, data, cfg, None)
            path = root/'report.json'
            report = json.loads(path.read_text())
            expected = report['runs'][str(seed)].pop()
            self.assertEqual(expected['scores']['adam64']['loss_queries'], 2*64*12)
            report['status'] = 'running'
            path.write_text(json.dumps(report))
            with patch.object(opt, 'apply_update', wraps=opt.apply_update) as step:
                opt.panel(root, data, cfg, None)
            self.assertEqual(step.call_count, 6)
            resumed = json.loads(path.read_text())['runs'][str(seed)][-1]
            self.assertEqual(resumed['scores'], expected['scores'])
            baseline = dict(config=cfg, runs={})
            opt.mq.train_seed(root, baseline, data, seed, opt.mq.QS)
            for q in (16, 32, 64):
                original = baseline['runs'][str(seed)][-1]['scores'][str(q)]
                for key in ('top1', 'loss', 'loss_queries'):
                    self.assertEqual(original[key], expected['scores'][f'sgd{q}'][key])
