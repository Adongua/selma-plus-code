"""Check matched head updates, feature order and C/D provenance."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from . import g2_cifar100_diagnose as diag
from .g2_fozo import initialize
from .grid_fot import training_stream


class LinearControls(unittest.TestCase):
    def test_sgd_matches_exact_batch_gradient_including_partial_batches(self):
        rng = torch.Generator().manual_seed(505)
        spec = dict(dim=7, classes=100)
        data = {split: diag.Cached(torch.randn(n, 7, generator=rng),
                                   torch.randint(100, (n,), generator=rng))
                for split, n in zip(diag.SPLITS, (6, 5, 5, 20))}
        seed = diag.SEEDS[0]
        b = diag.fit(data, spec, 'B', seed, 2, lambda **kw: None)
        a = diag.fit(data, spec, 'A', seed, 2, lambda **kw: None)
        self.assertEqual(a[0], b[0])
        self.assertEqual((b[-1]['step'], b[-1]['train_samples']), (12, 32))
        init = initialize(spec, dict(tokens=3, prompt_std=.01, head_std=.001), seed, 'cpu')
        w, bias = init['fozo_head'].values()
        stream = training_stream(data, SimpleNamespace(batch_size=4), seed, 0)
        for i in range(12):
            _, _, x, y = next(stream)
            grad = (F.linear(x, w, bias).softmax(1)-F.one_hot(y, 100))/len(y)
            w -= 1e-4 * (grad.T @ x)
            bias -= 1e-4 * grad.sum(0)
        val = data['val']
        ce = F.cross_entropy(F.linear(val.x, w, bias), val.y)
        self.assertAlmostEqual(float(ce), b[-1]['loss'], places=6)

    def test_match_complete_only_and_keep_seed_pairing(self):
        seeds = list(diag.SEEDS)
        cfg = dict(meta={'student_sha256': 'verified'}, seeds=seeds)
        c = dict(**cfg, format='g2_fozo_cifar100_v1', batch_size=4, head_std=.001,
                 head_lr=.0001, head_sigma=.001, lozo_rank=4, lozo_interval=100,
                 official_test_read=False, public_head_used=False)
        runs = []
        for i, seed in enumerate(seeds):
            scores = dict(fozo_head=dict(top1=.11+i/100), lozo_head=dict(top1=.12))
            runs.append(dict(seed=seed, observations=[dict(step=50010, samples=200000, scores=scores)]))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'report.json'
            self.assertIsNone(diag.reference(path, cfg))
            path.write_text(json.dumps(dict(status='completed', config=c, runs=runs)))
            ref = diag.reference(path, cfg)
            self.assertEqual(ref['C'][str(seeds[-1])]['top1'], .13)
            self.assertEqual(ref['D'][str(seeds[0])]['top1'], .12)
            self.assertIsNone(diag.reference(path, dict(cfg, meta={})))
            runs[-1]['observations'][-1]['step'] = 10002
            path.write_text(json.dumps(dict(status='completed', config=c, runs=runs)))
            self.assertIsNone(diag.reference(path, cfg))
