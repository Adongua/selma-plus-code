"""Paired checks for ViTLite CIFAR-100 at BS=256."""
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.model import fixture
from . import g2_lora, vitlite_mezo, vitlite_mezo_batch as study
from .epoch_compare import epoch_batches
from .test_g2_mezo import MiniImages


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.seed = study.SEEDS[0]
        self.sizes = [13334, 13333, 13333]
        self.data = {k: MiniImages(i) for i, k in enumerate(study.SPLITS)}
        for party in self.data.values():
            party.y[-1] = 99

    def args(self, arm, mode='pilot', root='.'):
        paths = [item for name in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits')
                 for item in ('--'+name, '.')]
        return study.parse_args([mode, 'cifar100', arm, '--device', 'cpu', '--output', root, *paths])

    def test_budgets_and_selected_rates(self):
        data = {k: range(n) for k, n in zip(study.SPLITS, self.sizes+[5000])}
        expected = {'A': ('zo-sft', 3e-6, 1e-4), 'B': ('zo-sft', 1e-5, 1e-4),
                    'C': ('zo-pt', 3e-5, 1e-3), 'D': ('zo-lora', 3e-5, 1e-3)}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(
                study, 'inputs', return_value=({'classes': 100}, {}, data, {})), patch.object(
                study, 'run_experiment', return_value={}) as train, patch.object(study, 'summary'):
            for arm, (method, lr, sigma) in expected.items():
                for mode, steps, count in [('pilot', 5000, 1), ('run', 20000, 1), ('confirm', 20000, 3)]:
                    study.run(self.args(arm, mode, tmp))
                    root, _, _, _, cfg, target, seeds, status = train.call_args.args
                    self.assertEqual(root, Path(tmp)/'train'/arm)
                    self.assertEqual((target, seeds), (steps, study.SEEDS[:count]))
                    self.assertEqual(status, 'pilot_only' if mode == 'pilot' else 'completed')
                    self.assertEqual((cfg['method'], cfg['lr'], cfg['head_lr'], cfg['sigma']),
                                     (method, lr, lr, sigma))
                    self.assertEqual((cfg['batch_size'], cfg['head_std']), (256, .001))
                    self.assertNotIn('steps_per_epoch', cfg)
                    self.assertFalse(cfg['public_head_used'] or cfg['official_test_read'])
                    self.assertTrue(all(g2_lora.evaluation_due(i, steps, cfg)
                                        for i in (156, 157, 312, 313, 4800, 5000)))

    def test_full_batches_follow_each_partys_original_order(self):
        # Five samples per party exercise a boundary within the second batch.
        old = [list(epoch_batches(self.data, i, 4, self.seed)) for i in (1, 2, 3)]
        batches = study.ViTLiteBatches(self.data, self.seed, 4)
        for party in range(3):
            for k in (1, 2):
                expected = torch.cat([r[k] for epoch in old for r in epoch if r[0] == party])
                actual = torch.cat([batches[i][k+1] for i in range(party, 9, 3)])
                torch.testing.assert_close(actual, expected[:12], atol=0, rtol=0)
        cfg = dict(batch_size=256, device='cpu')
        stream = list(study.batch_stream(self.data, cfg, self.seed, 4999, 5003))
        resume = list(study.batch_stream(self.data, cfg, self.seed, 5000, 5003))
        torch.testing.assert_close(stream[1:], resume, atol=0, rtol=0)
        self.assertEqual([r[1] for r in resume], [2, 0, 1])
        self.assertTrue(all(len(r[3]) == 256 for r in stream))

    def test_resumed_weights_and_validation_match_direct_run(self):
        spec, params = fixture()
        spec['classes'] = 100
        base = {k: v.float() for k, v in params.items() if not k.startswith('head.')}
        trainer = partial(g2_lora.train_seed, stream_factory=study.batch_stream)
        for arm in study.ARMS:
            cfg = study.config(self.args(arm), {}, [5]*3)
            cfg['eval_steps'] = [3, 6]
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                def train(root, steps):
                    return study.run_experiment(root, spec, base, self.data, cfg, steps, [self.seed],
                                                'pilot_only' if steps == 3 else 'completed', trainer=trainer)

                resumed, direct = Path(tmp)/'train'/arm, Path(tmp)/'direct'
                train(resumed, 3)
                result = train(resumed, 7)
                self.assertEqual(result, train(direct, 7))
                self.assertEqual(result, train(resumed, 3))
                weights = [torch.load(root/f'{self.seed}.pt', weights_only=True)['trainable']
                           for root in (resumed, direct)]
                torch.testing.assert_close(*weights, rtol=0, atol=0)
                rows = result['runs'][str(self.seed)]
                self.assertEqual([r['step'] for r in rows], [0, 3, 6, 7])
                self.assertEqual((rows[-1]['train_samples'], rows[-1]['queries']), (1792, 14))
                self.assertGreater(rows[-1]['head_delta_l2'], 0)
                self.assertEqual([r['coefficient']['count'] for r in rows[1:]], [3, 3, 1])
                with redirect_stdout(StringIO()) as output:
                    study.run(self.args(arm, 'status', tmp))
                self.assertIn('BS=256', output.getvalue())
                self.assertIn('训练批前向 14', output.getvalue())

    def test_bs4_reference_only_with_matching_input_and_rate(self):
        for arm, small_arm in [('A', 'B'), ('C', 'D'), ('D', 'F')]:
            args = self.args(arm)
            cfg = study.config(args, {'split_sha256': 'same'}, self.sizes)
            args.arm = small_arm
            small = vitlite_mezo.config(args, {'split_sha256': 'same'}, self.sizes)
            report = dict(config=cfg, runs={str(self.seed): [
                dict(step=i, train_samples=i*256, top1=.06) for i in (312, 313)]})
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/small_arm/'report.json'
                path.parent.mkdir()
                runs = {str(self.seed): [dict(train_samples=80000, top1=.04)]}
                path.write_text(json.dumps(dict(config=small, runs=runs)))
                with redirect_stdout(StringIO()) as out:
                    study.compare_bs4(report, Path(tmp))
                for count in (80000, 79872, 80128):
                    self.assertIn(str(count), out.getvalue())
                small['meta']['split_sha256'] = 'different'
                path.write_text(json.dumps(dict(config=small, runs=runs)))
                with redirect_stdout(StringIO()) as out:
                    study.compare_bs4(report, Path(tmp))
                self.assertIn('跳过对照', out.getvalue())
