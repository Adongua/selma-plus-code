"""Offline checks for the Tiny-ImageNet G2 probe and original ViT baselines."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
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
from . import g2_lora as baselines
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
            with patch('fot_transfer.vit21k_original.load_original', return_value=(
                    {}, {}, dict(backbone='original_vit_b16_21k'))) as load, patch.object(
                    tiny, 'load_source', side_effect=AssertionError):
                _, _, original, meta = tiny.prepare_tiny(args, False, original_checkpoint='vit.npz')
            load.assert_called_once_with('vit.npz', False, classes=200)
            self.assertEqual({k: v.indices for k, v in original.items()},
                             {k: v.indices for k, v in data.items()})
            self.assertFalse(meta['official_test_read'] or meta['official_val_read'])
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

    def test_original_baseline_budgets_and_status(self):
        data = {k: range(size) for k, size in zip(fx.SPLITS, [26667, 26667, 26666, 10000])}
        with TemporaryDirectory() as td, redirect_stdout(StringIO()) as out, patch.object(
                tiny, 'prepare_tiny', return_value=({}, {}, data, dict(smoke=False))), patch.object(
                baselines, 'train_seed') as train:
            common = ['--archive', '.', '--splits', '.', '--output', td, '--device', 'cpu',
                      '--dataset', 'tiny-imagenet']
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                baselines.parse_args(['pt', *common, '--student', '.'])
            common.extend(['--original-checkpoint', 'vit.npz'])
            for name in ('pt', 'lora-adamw', 'sft'):
                path = Path(td)/'original-vit-b16'/(name+'-v1')/'report.json'
                baselines.run(baselines.parse_args([name, *common, '--pilot']))
                pilot = json.loads(path.read_text())
                self.assertEqual((pilot['target'], pilot['seeds']), (1200, [20261107]))
                train.reset_mock()
                baselines.run(baselines.parse_args([name, *common]))
                self.assertEqual(train.call_count, 3)
                full = json.loads(path.read_text())
                cfg = full['config']
                self.assertEqual((cfg['steps_per_epoch'], full['target']), (20001, 100005))
                self.assertEqual((cfg['dataset'], cfg['format']),
                                 ('tiny-imagenet', baselines.ORIGINAL_FORMATS[name]))
                self.assertEqual((cfg['batch_size'], cfg['weight_decay'], cfg['head_lr']), (4, .01, .001))
                baselines.run(baselines.parse_args([name+'-status', *common]))
                self.assertIn(f'Tiny-ImageNet {name} | AdamW | completed', out.getvalue())
                with self.assertRaisesRegex(ValueError, 'Dataset mismatch'):
                    baselines.run(baselines.parse_args([name+'-status', *common, '--dataset', 'cifar100']))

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
