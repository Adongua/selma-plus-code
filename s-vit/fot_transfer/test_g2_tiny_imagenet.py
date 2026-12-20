"""Offline checks for the Tiny-ImageNet G2 probe."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from . import g2_cifar10_exact as fx
from . import g2_cifar100_diagnose as diag
from . import tiny_imagenet as tiny


class TinyTests(unittest.TestCase):
    def test_split_images_and_manifest(self):
        buf = BytesIO()
        Image.new('L', (64, 64), 150).save(buf, 'JPEG')
        classes = [f'n{i:08d}' for i in range(200)]
        with TemporaryDirectory() as td, redirect_stdout(StringIO()), patch.object(
                tiny, 'read_train', return_value=([buf.getvalue()] * 100000, classes)), patch.object(
                tiny, 'load_source', return_value=({}, {}, {})):
            args = SimpleNamespace(splits=Path(td)/'split.json', archive=None, student=None)
            _, _, data, _ = tiny.prepare_tiny(args, False)
            self.assertEqual(set(data), set(fx.SPLITS))
            self.assertEqual([len(data[k]) for k in fx.SPLITS], [26667, 26667, 26666, 10000])
            ids = [idx for d in data.values() for idx in d.indices]
            self.assertEqual(len(set(ids)), 90000)
            np.testing.assert_array_equal(np.bincount(np.array(ids)//500), np.full(200, 450))
            _, _, smoke, _ = tiny.prepare_tiny(args, True)
            val = smoke['val']
            self.assertEqual([idx//500 for idx in val.indices], list(range(200)))
            x, label = val.sample(199)
            self.assertEqual(label, 199)
            self.assertEqual(x.shape, (3, 224, 224))
            torch.testing.assert_close(x, torch.full_like(x, 150/127.5 - 1))
            args.splits.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                tiny.prepare_tiny(args, False)

    def test_head_matches_autograd(self):
        gen = torch.Generator().manual_seed(71)
        seed = fx.SEEDS[0]
        data = {k: fx.Cached(torch.randn(5, 7, generator=gen), torch.tensor([199, 1, 0, 101, 89]))
                for k in fx.SPLITS}
        expected = diag.fit(data, dict(classes=200, dim=7), 'A', seed, 1, lambda **kw: None)
        for k in fx.SPLITS[:-1]:
            data[k].x = F.pad(data[k].x, (0, 1), value=1.)
        cfg = dict(device='cpu', head_std=.001, lr=.001, epochs=1, steps_per_epoch=6,
                   samples_per_epoch=15, seeds=[seed], classes=200)
        report = dict(config=cfg, runs={})
        with TemporaryDirectory() as td:
            fx.train_seed(Path(td), report, data, seed, lambda **kw: None)
            for row, target in zip(report['runs'][str(seed)], expected, strict=True):
                self.assertEqual(row['correct'], target['correct'])
                self.assertAlmostEqual(row['loss'], target['loss'], places=5)
