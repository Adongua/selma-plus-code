"""Check the ViTLite LP feature path and the separation of downstream head state."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.model import fixture
from . import g2_cifar100_diagnose as cache
from .calibrate import extract_features
from .vitlite_lp import SPLITS, run_prepared, summary


class Split:
    def __init__(self, n, seed):
        self.x = torch.randn(n, 3, 4, 4, generator=torch.Generator().manual_seed(seed)) * .1
        self.labels = np.arange(n)
        self.indices = tuple(range(n))

    def __len__(self):
        return len(self.indices)

    def chunks(self, bs):
        for i in range(0, len(self), bs):
            ids = list(self.indices[i:i+bs])
            yield self.x[ids], torch.as_tensor(self.labels[ids])


class ViTLiteLPTests(unittest.TestCase):
    def test_cached_features_match_legacy_and_resume(self):
        spec, params = fixture()
        spec['classes'] = 100
        params = {k: v for k, v in params.items() if not k.startswith('head.')}
        args = SimpleNamespace(device='cpu', dataset='cifar100', eval_batch=4)
        images = {k: Split(8, i) for i, k in enumerate(SPLITS)}
        meta = dict(student_sha256='fixed')
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            def run():
                run_prepared(args, root, spec, params, images, meta, True, source='vitlite')

            run()
            report = json.loads((root/'report.json').read_text())
            self.assertEqual(set(report['features']['vitlite']), set(SPLITS))
            self.assertIn('ViTLite CIFAR-100', summary(report))
            self.assertEqual(report['status'], 'smoke_only')
            rows = next(iter(report['runs'].values()))
            head = torch.load(root/rows[-1]['file'], weights_only=True)['head']
            self.assertEqual(tuple(head.shape), (100, spec['dim'] + 1))
            val = images['val']
            actual, y = torch.load(root/'vitlite-val.pt', weights_only=True)
            val.x = val.x.double()
            expected, labels, _ = extract_features(spec, params, val, 'cpu', 4, True, 'val')
            torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(y, labels)
            report['status'] = 'running'
            rows.pop()
            (root/'report.json').write_text(json.dumps(report))
            with patch.object(cache, 'extract', side_effect=AssertionError):
                run()
            resumed = json.loads((root/'report.json').read_text())
            last = next(iter(resumed['runs'].values()))[-1]
            restored = torch.load(root/last['file'], weights_only=True)['head']
            torch.testing.assert_close(head, restored, atol=0, rtol=0)
            meta['student_sha256'] = 'different'
            with self.assertRaisesRegex(ValueError, 'Changed inputs'):
                run()
