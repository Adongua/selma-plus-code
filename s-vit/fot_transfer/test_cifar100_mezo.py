"""CPU regressions for the original ViT-B/16 CIFAR-100 MeZO sweep."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.model import fixture, forward
from . import cifar100_mezo as study
from .g2_cifar import Images


def parties():
    images = np.random.default_rng(321).integers(256, size=(15, 3, 32, 32), dtype=np.uint8)
    labels = np.arange(15) % 3
    return {f'party-{i}': Images({'train': (images, labels)}, 'train', range(i*5, i*5+5), 224)
            for i in range(3)}


class MezoStudyTests(unittest.TestCase):
    def test_recipe_and_schedule(self):
        self.assertEqual(study.ARMS, dict(A=(64, 1e-5), B=(128, 1e-5), C=(256, 1e-5),
                                          D=(256, 1e-4), ref4=(4, 1e-5)))
        self.assertEqual(study.STEPS, dict(smoke=2, pilot=5000, run=20000))
        for budget in (320000, 1280000):
            for arm in 'ABCD':
                self.assertIn(budget//study.ARMS[arm][0], study.MILESTONES)

    def test_crops_paired_across_batches_and_mid_epoch_restart(self):
        data = parties()
        # The larger batch needs the end of one shuffle and the next shuffle.
        small = study.TrainBatches(data, 9, 3)
        large = study.TrainBatches(data, 9, 6)
        for i in range(3):
            owner, start, ids = large.indices(i)
            self.assertEqual((owner, start), (i, 0))
            self.assertEqual(sorted(ids[:5]), list(data[f'party-{i}'].indices))
            self.assertIn(ids[-1], ids[:5])
            _, pixels, labels = large[i]
            self.assertEqual(pixels.shape, (6, 224, 224, 3))
            self.assertEqual(pixels.dtype, torch.uint8)
            left, right = small[i], small[i+3]
            for k, expected in [(1, pixels), (2, labels)]:
                self.assertTrue(torch.equal(torch.cat((left[k], right[k])), expected))
        restart = study.TrainBatches(data, 9, 3)
        for idx in (4, 11, 32):
            torch.testing.assert_close(small[idx], restart[idx], rtol=0, atol=0)

    def test_two_sided_update_and_checkpoint_round_trip(self):
        spec, base = fixture()
        # Keep the fixture's 2x2 token grid on real 224x224 crops.
        spec['stride'] = [222, 222]
        spec['pre_ln_ffn'] = True
        spec['blocks'][0]['paths'] = ['softmax']*3
        base = {k: v.float() for k, v in base.items()}
        for name in ('head.weight', 'head.bias'):
            base[name].zero_()
        data = parties()
        data['val'] = parties()['party-0']
        cfg = dict(device='cpu', batch_size=3, eval_batch=3, lr=1e-5, sigma=1e-3,
                   meta=dict(smoke=False), arm='A', seed=study.SEED)
        def train(root, steps, config=cfg):
            return study.run_experiment(root, spec, base, data, config, steps, [study.SEED],
                                        'pilot_only' if steps == 2 else 'completed',
                                        trainer=study.train_seed)

        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            a, b = Path(directory)/'a', Path(directory)/'b'
            probes = []
            def observe(spec, ops, x, prompt):
                self.assertIsInstance(ops, study.OriginalOps)
                self.assertFalse(torch.is_grad_enabled())
                probes.append((x, ops.params))
                return forward(spec, ops, x, prompt)

            with patch('fot_transfer.full_zo.forward', side_effect=observe):
                pilot = train(a, 2)
            self.assertEqual(len(probes), 4)
            self.assertIs(probes[0][0], probes[1][0])
            self.assertIs(probes[2][0], probes[3][0])
            z = study.Directions('mezo', study.SEED, 1, 1).sample(base, 1)
            for k in base:
                for i, sign in enumerate((1, -1)):
                    expected = torch.add(base[k], z[k], alpha=sign*cfg['sigma'])
                    torch.testing.assert_close(probes[i][1][k], expected, atol=0, rtol=0)
            self.assertEqual(pilot['status'], 'pilot_only')
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                train(a, 5, dict(cfg, batch_size=4))
            resumed, direct = train(a, 7), train(b, 7)
            rows = resumed['runs'][str(study.SEED)]
            self.assertEqual(rows[-1], direct['runs'][str(study.SEED)][-1])
            self.assertAlmostEqual(rows[0]['loss'], np.log(3))
            self.assertEqual((rows[-1]['queries'], rows[-1]['train_samples'],
                              rows[-1]['image_forwards']), (14, 21, 42))
            self.assertTrue(all(d > 0 for d in rows[-1]['delta_l2'].values()))
            weights = [torch.load(d/f'{study.SEED}.pt', weights_only=True)['params'] for d in (a, b)]
            torch.testing.assert_close(*weights, rtol=0, atol=0)
            with patch.object(study, 'train_seed', side_effect=AssertionError):
                self.assertEqual(train(a, 2), resumed)
                self.assertEqual(train(a, 7), resumed)
            self.assertEqual(json.loads((a/'report.json').read_text()), resumed)
