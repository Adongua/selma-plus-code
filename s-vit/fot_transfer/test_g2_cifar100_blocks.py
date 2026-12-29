"""Check projected class-block queries against explicit parameter perturbations."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F

from . import g2_cifar100_blocks as study


class BlockTests(unittest.TestCase):
    def test_projection_matches_each_full_loss_and_sgd_step(self):
        rng = torch.Generator().manual_seed(97)
        arms = dict(dense=dict(groups=1, repeats=3, lr=1e-4, beta=0.),
                    split=dict(groups=3, repeats=1, lr=.0003, beta=.9),
                    row=dict(groups=7, repeats=2, lr=.0003, beta=.9),
                    single=dict(groups=1, repeats=1, lr=1e-4, beta=0.))
        for b in (1, 2, 4):
            h = torch.randn(4, 7, 6, generator=rng, dtype=torch.double)
            x = torch.randn(b, 6, generator=rng, dtype=torch.double)
            x[:, -1] = 1.
            y = torch.arange(b) % 2
            z = torch.randn(3, 7, 6, generator=rng, dtype=torch.double)
            perm = torch.randperm(7, generator=rng)
            # List the class sets explicitly for an uneven 3-way partition.
            partitions = [[range(7)], [range(3), range(3, 5), range(5, 7)],
                          [[i] for i in range(7)], [range(7)]]
            sigma = .001
            expected = torch.zeros_like(h)
            for i, arm in enumerate(arms.values()):
                for ranks in partitions[i]:
                    mask = torch.tensor([int(v) in ranks for v in perm])
                    for direction in z[:arm['repeats']]:
                        probe = direction * mask[:, None]
                        losses = [F.cross_entropy(F.linear(x, h[i]+s*sigma*probe), y)
                                  for s in (1, -1)]
                        expected[i] += (losses[0]-losses[1])/(2*sigma*arm['repeats'])*probe
            plan = study.ProbePlan(arms, h)
            actual = plan.estimate(h, z, x, y, perm, sigma)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
            v = torch.randn(h.shape, generator=rng, dtype=h.dtype)
            new_h, new_v = h.clone(), v.clone()
            for i, arm in enumerate(arms.values()):
                new_v[i] = arm['beta']*v[i]+expected[i]
                new_h[i] -= arm['lr']*new_v[i]
            plan.update(h, v, z, x, y, perm, sigma)
            torch.testing.assert_close(h, new_h, atol=1e-12, rtol=0)
            torch.testing.assert_close(v, new_v, atol=1e-10, rtol=0)

    def test_full_panel_resume_costs_and_tamper_detection(self):
        rng = torch.Generator().manual_seed(12)
        data = {key: study.Cached(torch.randn(5, 9, generator=rng), torch.arange(5))
                for key in study.SPLITS}
        for key in study.SPLITS[:-1]:
            data[key].x[:, -1] = 1.
        data['val'].x = data['val'].x[:, :-1]
        cfg = dict(device='cpu', smoke=False, seeds=[1, 2], arms=study.experiments(),
                   epochs=2, head_std=.001, sigma=.001, steps_per_epoch=6, samples_per_epoch=15,
                   noise_batches=2)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            study.panel(root, cfg, data)
            path = root/'report.json'
            report = json.loads(path.read_text())
            self.assertEqual(report['status'], 'completed')
            rows = report['runs']['2']
            initial = report['initial_noise']['2']
            self.assertEqual(initial['mom_row4']['loss_queries'], 2*4*400)
            self.assertEqual(initial['sgd_block64'], initial['mom_block64'])
            self.assertGreater(initial['sgd_dense1']['variance'], initial['sgd_block100']['variance'])
            self.assertEqual(len({s['loss'] for s in rows[0]['scores'].values()}), 1)
            scores = rows[-1]['scores']
            for name, probes, projections in [('sgd_dense1', 2, 1), ('mom_dense64', 128, 64),
                                               ('mom_block64', 128, 1), ('sgd_block100', 200, 1),
                                               ('mom_row4', 800, 4)]:
                self.assertEqual(scores[name]['loss_queries'], 12*probes)
                self.assertEqual(scores[name]['direction_projections'], 12*projections)
                self.assertEqual(scores[name]['center_projections'], 12)
            checkpoint = root/rows.pop()['file']
            first = torch.load(checkpoint, weights_only=True)
            report['status'] = 'interrupted'
            path.write_text(json.dumps(report))
            study.panel(root, cfg, data)
            second = torch.load(checkpoint, weights_only=True)
            for key in ('heads', 'velocity'):
                self.assertTrue(torch.equal(first[key], second[key]))
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                study.panel(root, dict(cfg, sigma=.005), data)
            path.write_text(json.dumps(report))
            (root/rows[-1]['file']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                study.panel(root, cfg, data)
