"""CPU checks for the large-batch G2 MeZO runner."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from hattention.vit21k import StudentOps
from training.model import fixture
from . import g2_cifar, g2_cifar100_mezo as study
from .cifar100_mezo import TrainBatches
from .full_zo import update
from .test_cifar100_mezo import parties
from .tiny_imagenet import TinyImages


@patch.dict(g2_cifar.SCALES, {0: .75}, clear=True)
class G2MezoStudyTests(unittest.TestCase):
    def setUp(self):
        self.spec, params = fixture()
        self.spec.update(stride=[222, 222], pre_ln_ffn=True)
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.base = {k: v.float() for k, v in params.items()}
        for name in ('head.weight', 'head.bias'):
            self.base[name].zero_()
        self.meta = dict(residual_scale=.02, smoke=False)
        self.data = parties()
        self.data['val'] = parties()['party-0']
        self.seed = study.SEEDS[0]

    def train(self, root, cfg, steps, seeds=study.SEEDS[:1]):
        return study.run_experiment(root, self.spec, self.base, self.data, cfg, steps, seeds,
                                    'pilot_only' if steps == 2 else 'completed',
                                    trainer=study.train_seed)

    def test_recipe_and_trainable_sets(self):
        self.assertEqual(study.STEPS, dict(smoke=2, pilot=5000, run=20000, confirm=20000))
        self.assertEqual(study.ARMS, dict(A=('ZO-SFT', 1e-5), B=('ZO-SFT', 1e-4),
                                          C=('ZO-PT', 1e-4), D=('ZO-LoRA', 1e-4)))
        head = {'head.weight', 'head.bias'}
        lora = {f'b0.{part}.{suffix}' for part in 'qv' for suffix in 'AB'}
        expected = dict(A=set(self.base), B=set(self.base), C=head | {'prompt'}, D=head | lora)
        for arm, (_, lr) in study.ARMS.items():
            cfg = study.config(arm, self.meta, 'cpu')
            self.assertEqual((cfg['lr'], cfg['head_lr'], cfg['batch_size'], cfg['sigma']),
                             (lr, lr, 256, .001))
            params = study.initial_params(self.spec, self.base, cfg, self.seed)
            self.assertEqual(set(params), expected[arm])
            for k in head:
                self.assertEqual(torch.count_nonzero(params[k]).item(), 0)
            if arm == 'C':
                self.assertEqual(params['prompt'].shape, (3, self.spec['dim']))
            if arm == 'D':
                self.assertEqual((cfg['rank'], cfg['alpha']), (4, 4))
                self.assertTrue(all(not torch.count_nonzero(params[k]) for k in lora if k.endswith('.B')))

    def test_tiny_jpeg_batches_and_resume(self):
        self.spec['classes'] = 200
        self.base['head.weight'] = torch.zeros(200, self.spec['dim'])
        self.base['head.bias'] = torch.zeros(200)
        images = []
        for i in range(15):
            buf = io.BytesIO()
            image = Image.new('L', (64, 64), 90) if i == 0 else Image.new('RGB', (64, 64), (i, 90, 128))
            image.save(buf, 'JPEG')
            images.append(buf.getvalue())
        archive = {'train': (images, np.arange(199, 184, -1))}
        self.data = {f'party-{i}': TinyImages(archive, 'train', range(i, 15, 3), 224) for i in range(3)}
        self.data['val'] = self.data['party-0']
        _, pixels, labels = TrainBatches(self.data, self.seed, 5)[0]
        self.assertEqual(sorted(labels.tolist()), [187, 190, 193, 196, 199])
        self.assertEqual(pixels.shape, (5, 224, 224, 3))
        self.assertTrue(torch.all(pixels[labels == 199] == 90))
        for arm in ('A', 'C', 'D'):
            cfg = dict(study.config(arm, self.meta, 'cpu', 'tiny-imagenet'), batch_size=3)
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                root = Path(tmp)
                self.train(root, cfg, 2)
                rows = self.train(root, cfg, 4)['runs'][str(self.seed)]
                direct = self.train(root/'direct', cfg, 4)['runs'][str(self.seed)]
                self.assertAlmostEqual(rows[0]['loss'], math.log(200))
                self.assertEqual(rows[-1], direct[-1])
                self.assertEqual((rows[-1]['queries'], rows[-1]['image_forwards']), (8, 24))
                self.assertTrue(all(d > 0 for d in rows[-1]['delta_l2'].values()))

    def test_tiny_budget_and_report_isolation(self):
        data = {f'party-{i}': range(n) for i, n in enumerate((26667, 26667, 26666))}
        data['val'] = range(10000)
        spec = dict(self.spec, classes=200)
        base = dict(self.base)
        base['head.weight'] = torch.zeros(200, spec['dim'])
        base['head.bias'] = torch.zeros(200)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out, patch(
                'fot_transfer.tiny_imagenet.prepare_tiny', return_value=(spec, base, data, self.meta)
                ) as prepare, patch.object(study, 'train_seed'):
            args = SimpleNamespace(output=Path(tmp), stage='run', arm='C', dataset='tiny-imagenet', device='cpu')
            study.run(args)
            prepare.assert_called_once_with(args, False)
            result = json.loads((args.output/'train/C/report.json').read_text())
            self.assertEqual((result['target'], result['seeds']), (20000, [20261107]))
            self.assertEqual(result['config']['batch_size'], 256)
            self.assertNotEqual(result['config']['study'], study.STUDY)
            args.stage = 'status'
            study.run(args)
            self.assertIn('Tiny-ImageNet ZO-PT', out.getvalue())
            args.dataset = 'cifar100'
            with self.assertRaisesRegex(ValueError, 'Unexpected G2 MeZO report'):
                study.run(args)
            prepare.assert_called_once()

    def test_matches_full_scaled_g2_update(self):
        cfg = dict(study.config('A', self.meta, 'cpu'), batch_size=3)
        _, pixels, y = TrainBatches(self.data, self.seed, 3)[0]
        x = pixels.permute(0, 3, 1, 2).contiguous().float().div_(255.).sub_(.5).div_(.5)
        ops = StudentOps(self.base)
        sampler = g2_cifar.ScaledDirections('mezo', self.seed, self.meta['residual_scale'])
        zero = x.new_zeros(self.spec['patches'], self.spec['dim'])
        update(self.spec, ops, x, y, zero, sampler, 1, cfg['sigma'], cfg['lr'])
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.train(Path(tmp), cfg, 1)
            actual = torch.load(Path(tmp)/f'{self.seed}.pt', weights_only=True)['params']
        torch.testing.assert_close(actual, ops.params, rtol=0, atol=0)

    def test_resume_and_confirmation(self):
        original = {k: v.clone() for k, v in self.base.items()}
        for arm in ('A', 'C', 'D'):
            cfg = dict(study.config(arm, self.meta, 'cpu'), batch_size=3)
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                a, b = Path(tmp)/'resume', Path(tmp)/'direct'
                self.train(a, cfg, 2)
                with self.assertRaisesRegex(ValueError, 'Incompatible'):
                    self.train(a, dict(cfg, sigma=.1), 4)
                single = self.train(a, cfg, 4)
                direct = self.train(b, cfg, 4)
                weights = [torch.load(root/f'{self.seed}.pt', weights_only=True)['params']
                           for root in (a, b)]
                torch.testing.assert_close(*weights, rtol=0, atol=0)
                rows = single['runs'][str(self.seed)]
                self.assertAlmostEqual(rows[0]['loss'], math.log(3))
                self.assertEqual(rows[-1], direct['runs'][str(self.seed)][-1])
                self.assertEqual((rows[-1]['queries'], rows[-1]['train_samples'],
                                  rows[-1]['image_forwards']), (8, 12, 24))
                self.assertIsInstance(rows[-1]['failures'], list)
                self.assertTrue(all(value > 0 for value in rows[-1]['delta_l2'].values()))
                with patch.object(study, 'train_seed', wraps=study.train_seed) as trainer:
                    confirmed = self.train(a, cfg, 4, study.SEEDS)
                    self.assertEqual([call.args[-1] for call in trainer.call_args_list], list(study.SEEDS[1:]))
                    self.assertEqual(self.train(a, cfg, 4), confirmed)
                    self.assertEqual(self.train(a, cfg, 4, study.SEEDS), confirmed)
                    self.assertEqual(trainer.call_count, 2)
                self.assertEqual(json.loads((a/'report.json').read_text()), confirmed)
                self.assertEqual(confirmed['runs'][str(self.seed)], rows)
                self.assertTrue(all(r[-1]['step'] == 4 for r in confirmed['runs'].values()))
                with redirect_stdout(io.StringIO()) as out:
                    study.summary(confirmed)
                self.assertIn('n=3', out.getvalue())
                self.assertIn('±', out.getvalue())
                torch.testing.assert_close(self.base, original, rtol=0, atol=0)

    def test_interrupted_confirmation_keeps_all_seeds(self):
        cfg = dict(study.config('C', self.meta, 'cpu'), batch_size=3)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            single = self.train(root, cfg, 4)
            with patch.object(study, 'train_seed', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.train(root, cfg, 4, study.SEEDS)
            for steps in (2, 4):
                report = self.train(root, cfg, steps)
                self.assertEqual(report['status'], 'interrupted')
                self.assertEqual(report['seeds'], list(study.SEEDS))
            confirmed = self.train(root, cfg, 4, study.SEEDS)
            self.assertEqual(confirmed['status'], 'completed')
            self.assertNotIn('error', confirmed)
            self.assertEqual(confirmed['runs'][str(self.seed)], single['runs'][str(self.seed)])
            self.assertEqual(len(confirmed['runs']), 3)
