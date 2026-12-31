"""Check the ViTLite MeZO experiment against the matching LP and direct training."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.model import fixture
from . import g2_lora, vitlite_mezo as study
from .g2_fozo import initialize
from .test_g2_mezo import MiniImages


class ViTLiteMeZOTests(unittest.TestCase):
    def setUp(self):
        self.spec, weights = fixture()  # ViTLite normalized skip and one head of each type
        self.base = {k: v.float() for k, v in weights.items() if not k.startswith('head.')}
        self.seed = study.SEEDS[0]
        self.data = {k: MiniImages(i) for i, k in enumerate(study.SPLITS)}

    def config(self, method, classes=10, sizes=(13334, 13333, 13333), arm=None):
        args = SimpleNamespace(stage='pilot', method=method, dataset=f'cifar{classes}',
                               device='cpu', eval_batch=4, arm=arm)
        return study.config(args, {'student_sha256': 'example'}, list(sizes))

    def test_identical_heads_scopes_and_budget(self):
        for n in (10, 100):
            spec = dict(self.spec, classes=n)
            head = initialize(spec, dict(head_std=.001, tokens=3, prompt_std=0.),
                              self.seed, 'cpu')['fozo_head']
            for method in ('zo-sft', 'zo-pt', 'zo-lora'):
                cfg = self.config(method, n)
                self.assertEqual(cfg['steps_per_epoch'], 10002)
                self.assertEqual(study.schedule('pilot', 10002), (1200, (self.seed,), 'pilot_only'))
                self.assertEqual(study.schedule('run', 10002), (50010, study.SEEDS, 'completed'))
                rates = (1e-5, 1e-4) if method == 'zo-sft' else (1e-4, 1e-3)
                self.assertEqual((cfg['lr'], cfg['sigma']), rates)
                self.assertEqual(cfg['lr'], cfg['head_lr'])
                trainable = g2_lora.initialize_trainable(spec, cfg, self.seed, self.base)
                for key, value in head.items():
                    torch.testing.assert_close(trainable['head.'+key], value, atol=0, rtol=0)
                other = set(trainable) - {'head.weight', 'head.bias'}
                expected = {'zo-sft': set(self.base), 'zo-pt': {'prompt'},
                            'zo-lora': {'b0.q.A', 'b0.q.B', 'b0.v.A', 'b0.v.B'}}
                self.assertEqual(other, expected[method])
                if method == 'zo-pt':
                    self.assertEqual(trainable['prompt'].shape, (3, spec['dim']))
                if method == 'zo-lora':
                    self.assertEqual((cfg['rank'], cfg['alpha']), (4, 4))

    def test_two_queries_and_exact_pilot_resume(self):
        spec = dict(self.spec, classes=10)
        original = {k: v.clone() for k, v in self.base.items()}
        for method in ('zo-sft', 'zo-pt', 'zo-lora'):
            cfg = self.config(method, sizes=(5, 5, 5))
            with self.subTest(method=method), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'cifar10'/'train'/method
                direct = Path(tmp)/'direct'

                def train(path, pilot=False, settings=cfg):
                    return study.run_experiment(
                        path, spec, self.base, self.data, settings, 2 if pilot else 6,
                        study.SEEDS[:1] if pilot else study.SEEDS,
                        'pilot_only' if pilot else 'completed', trainer=g2_lora.train_seed)

                with patch.object(g2_lora, 'predict', wraps=g2_lora.predict) as calls:
                    train(root, pilot=True)
                probes = [call.args for call in calls.call_args_list if not call.args[1].audit]
                self.assertEqual(len(probes), 4)
                for plus, minus in zip(probes[::2], probes[1::2]):
                    self.assertIs(plus[2], minus[2])
                    self.assertFalse(any(t.requires_grad for t in plus[1].params.values()))
                with self.assertRaisesRegex(ValueError, 'Incompatible'):
                    train(root, settings=dict(cfg, sigma=.03))
                resumed = train(root)
                reference = train(direct)
                for seed in study.SEEDS:
                    last = resumed['runs'][str(seed)][-1]
                    self.assertEqual(last, reference['runs'][str(seed)][-1])
                    self.assertEqual((last['queries'], last['train_samples']), (12, 15))
                    self.assertGreater(last['head_delta_l2'], 0)
                    key = {'zo-sft': 'backbone_delta_l2', 'zo-pt': 'prompt_delta_l2',
                           'zo-lora': 'b_norm'}[method]
                    self.assertGreater(last[key], 0)
                    states = [torch.load(d/f'{seed}.pt', weights_only=True) for d in (root, direct)]
                    torch.testing.assert_close(states[0]['trainable'], states[1]['trainable'], atol=0, rtol=0)
                self.assertEqual(train(root, pilot=True), resumed)
                torch.testing.assert_close(self.base, original, rtol=0, atol=0)
                with redirect_stdout(StringIO()) as out:
                    study.run(SimpleNamespace(output=Path(tmp), dataset='cifar10', method=method, stage='status'))
                self.assertIn(f'ViTLite CIFAR-10 {method} | MeZO | completed', out.getvalue())
                self.assertIn('n=3', out.getvalue())

    def test_preexisting_range_failure_is_reported(self):
        cfg = self.config('zo-pt')
        params = g2_lora.initialize_trainable(self.spec, cfg, self.seed, self.base)
        self.base['b0.fc1.bias'].fill_(15.)
        row = g2_lora.evaluate(self.spec, self.base, params, self.data['val'], cfg)
        self.assertIn('b0.gelu_input', row['failures'])
        self.assertGreater(row['out_of_range']['b0.gelu_input'][1], 12)

    def test_lr_pairs_change_only_rate_and_monitoring(self):
        expected = [('zo-sft', 1e-6), ('zo-sft', 3e-6), ('zo-pt', 1e-5),
                    ('zo-pt', 3e-5), ('zo-lora', 1e-5), ('zo-lora', 3e-5)]
        self.assertEqual(study.LR_ARMS, dict(zip('ABCDEF', expected)))
        for arm, (method, rate) in study.LR_ARMS.items():
            cfg = self.config(method, arm=arm)
            self.assertEqual(cfg, dict(self.config(method), arm=arm, eval_interval=1667,
                                       lr=rate, head_lr=rate))
            target, seeds, status = study.schedule('run', cfg['steps_per_epoch'], arm)
            self.assertEqual((target, seeds, status), (20004, (20261107,), 'completed'))
            checks = [i for i in range(target+1) if g2_lora.evaluation_due(i, target, cfg)]
            self.assertEqual(checks, sorted([*range(0, 20005, 1667), 400, 1200, 4800]))

    def test_cifar100_selected_rates_and_budgets(self):
        paths = [arg for name in ('checkpoint', 'mpcvit-root', 'fixed-student', 'archive', 'splits', 'output')
                 for arg in ('--'+name, '.')]
        for arm, method, lr, sigma in [('B', 'zo-sft', 3e-6, 1e-4), ('D', 'zo-pt', 3e-5, 1e-3),
                                       ('F', 'zo-lora', 3e-5, 1e-3)]:
            for stage, steps, seeds in [('run', 20004, study.SEEDS[:1]), ('confirm', 50010, study.SEEDS)]:
                args = study.parse_args([stage, 'cifar100', '--arm', arm, *paths])
                cfg = study.config(args, {}, [13334, 13333, 13333])
                self.assertEqual((args.method, cfg['lr'], cfg['head_lr'], cfg['sigma']), (method, lr, lr, sigma))
                self.assertEqual((cfg['dataset'], cfg['batch_size'], cfg['eval_interval']), ('cifar100', 4, 1667))
                self.assertEqual(study.schedule(stage, cfg['steps_per_epoch'], arm), (steps, seeds, 'completed'))
        for arm in 'ACE':
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                study.parse_args(['run', 'cifar100', '--arm', arm, *paths])
        self.assertEqual(study.parse_args(['run', 'cifar10', '--arm', 'A', *paths]).method, 'zo-sft')
        self.assertIsNone(study.parse_args(['pilot', 'cifar100', 'zo-sft', *paths]).arm)

    def test_cifar100_pilot_and_confirmation_with_last_class(self):
        spec = dict(self.spec, classes=100)
        for dataset in self.data.values():
            dataset.y[-1] = 99
        for arm in study.SELECTED:
            method, _ = study.LR_ARMS[arm]
            cfg = self.config(method, classes=100, sizes=(5, 5, 5), arm=arm)
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'cifar100'
                args = SimpleNamespace(output=Path(tmp), dataset='cifar100', method=method,
                                       stage='status', arm=arm, reference=None)
                pilot = study.run_experiment(root/'train'/arm, spec, self.base, self.data, cfg,
                                             *study.schedule('run', 6, arm), trainer=g2_lora.train_seed)
                with redirect_stdout(StringIO()) as out:
                    study.run(args)
                self.assertIn(f'ViTLite CIFAR-100 {method}', out.getvalue())
                self.assertIn('训练批前向 24', out.getvalue())
                dest = root/'confirm'/arm
                full = study.run_experiment(dest, spec, self.base, self.data, cfg,
                                            *study.schedule('confirm', 6, arm), trainer=study.train_confirmation_seed)
                rows = pilot['runs'][str(self.seed)]
                self.assertEqual(full['runs'][str(self.seed)][:len(rows)], rows)
                self.assertEqual(full, study.run_experiment(root/'direct', spec, self.base, self.data, cfg,
                                                           30, study.SEEDS, 'completed', trainer=g2_lora.train_seed))
                args.stage = 'confirm-status'
                with redirect_stdout(StringIO()) as out:
                    study.run(args)
                self.assertIn(f'ViTLite CIFAR-100 {method}', out.getvalue())
                self.assertIn('第 5 轮 | n=3', out.getvalue())
                self.assertIn('未参与预实验', out.getvalue())

    def test_lr_resume_matches_uninterrupted_windows_and_displacement(self):
        spec = dict(self.spec, classes=10)
        for arm in 'ACE':
            method, _ = study.LR_ARMS[arm]
            cfg = dict(self.config(method, sizes=(5, 5, 5), arm=arm), eval_interval=4)
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                def train(path, target):
                    return study.run_experiment(path, spec, self.base, self.data, cfg, target,
                                                [self.seed], 'completed', trainer=g2_lora.train_seed)

                root = Path(tmp)/'resume'
                train(root, 4)
                resumed = train(root, 12)
                self.assertEqual(resumed, train(Path(tmp)/'direct', 12))
                rows = resumed['runs'][str(self.seed)]
                self.assertEqual([r['step'] for r in rows], [0, 4, 6, 8, 12])
                self.assertEqual([r['coefficient']['count'] for r in rows[1:]], [4, 2, 2, 4])
                self.assertEqual((rows[-1]['queries'], rows[-1]['train_samples']), (24, 30))
                start = g2_lora.initialize_trainable(spec, cfg, self.seed, self.base)
                end = torch.load(root/f'{self.seed}.pt', weights_only=True)['trainable']
                diff = torch.cat([(end[k] - v.detach()).flatten() for k, v in start.items()
                                  if not k.startswith('head.')])
                group = {'A': 'backbone', 'C': 'prompt', 'E': 'lora'}[arm]
                self.assertAlmostEqual(rows[-1][group+'_delta_l2'], diff.norm().item(), places=6)
                with patch.object(g2_lora, 'mezo_step', side_effect=AssertionError):
                    self.assertEqual(train(root, 12), resumed)

    def test_lr_status_tracks_transient_failures_and_pairs_only_matching_seed(self):
        cfg = self.config('zo-sft', arm='A')
        rows = []
        for step, failures, coeffs in [(0, ['b0'], []), (10002, ['b0', 'b1'], [-5., 2.]),
                                       (20004, ['b0'], [4.])]:
            row = dict(step=step, failures=failures, top1=.6, loss=1.,
                       backbone_delta_l2=.01, head_delta_l2=.02)
            g2_lora.record_stability(row, rows, coeffs, {}, {})
            rows.append(row)
        self.assertEqual(rows[1]['coefficient']['max_abs_step'], 10001)
        self.assertEqual([r['new_failures'] for r in rows], [[], ['b1'], []])
        report = dict(config=cfg, status='completed', target=20004, runs={str(self.seed): rows})
        old = dict(config=self.config('zo-sft'),
                   runs={str(self.seed): [dict(step=10002, top1=.45), dict(step=20004, top1=.35)],
                         str(self.seed+1): [dict(step=20004, top1=.99)]})
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'zo-sft'/'report.json'
            path.parent.mkdir()
            path.write_text(json.dumps(old))
            with redirect_stdout(StringIO()) as out:
                study.lr_summary(report, 'zo-sft', Path(tmp))
            self.assertIn("首次观测到新增越界 10002 步 ['b1']", out.getvalue())
            self.assertIn('同种子差 +15.00 pp', out.getvalue())
            self.assertIn('同种子差 +25.00 pp', out.getvalue())
            self.assertEqual(json.loads(path.read_text()), old)
            old['config']['meta']['student_sha256'] = 'different'
            path.write_text(json.dumps(old))
            with redirect_stdout(StringIO()) as out:
                study.lr_summary(report, 'zo-sft', Path(tmp))
            self.assertIn('跳过配对', out.getvalue())
            self.assertNotIn('同种子差', out.getvalue())

    def test_confirmation_reuses_two_epochs_and_matches_direct_training(self):
        spec = dict(self.spec, classes=10)
        self.assertEqual(study.SELECTED, ('B', 'D', 'F'))
        for arm in study.SELECTED:
            method, _ = study.LR_ARMS[arm]
            self.assertEqual(study.schedule('confirm', 10002, arm), (50010, study.SEEDS, 'completed'))
            cfg = self.config(method, sizes=(5, 5, 5), arm=arm)
            with self.subTest(arm=arm), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'cifar10'
                sweep, dest = root/'train'/arm, root/'confirm'/arm

                def train(path, stage, trainer=g2_lora.train_seed):
                    budget = study.schedule(stage, cfg['steps_per_epoch'], arm)
                    return study.run_experiment(path, spec, self.base, self.data, cfg, *budget,
                                                trainer=trainer)

                train(sweep, 'run')
                files = {p: p.read_bytes() for p in sweep.iterdir()}
                with patch.object(g2_lora, 'mezo_step', wraps=g2_lora.mezo_step) as updates:
                    resumed = train(dest, 'confirm', study.train_confirmation_seed)
                self.assertEqual([call.args[5] for call in updates.call_args_list],
                                 [*range(13, 31), *range(1, 31), *range(1, 31)])
                self.assertEqual({p: p.read_bytes() for p in sweep.iterdir()}, files)
                direct = root/'direct'
                self.assertEqual(resumed, train(direct, 'confirm'))
                for seed in study.SEEDS:
                    states = [torch.load(path/f'{seed}.pt', weights_only=True)
                              for path in (dest, direct)]
                    torch.testing.assert_close(states[0]['trainable'], states[1]['trainable'],
                                               atol=0, rtol=0)
                with patch.object(g2_lora, 'mezo_step', side_effect=AssertionError):
                    self.assertEqual(resumed, train(dest, 'confirm', study.train_confirmation_seed))
                with redirect_stdout(StringIO()) as out:
                    study.run(SimpleNamespace(output=Path(tmp), dataset='cifar10', method=method,
                                              stage='confirm-status', arm=arm, reference=None))
                self.assertIn('第 5 轮 | n=3', out.getvalue())
                self.assertIn('未参与选参', out.getvalue())

    def test_confirmation_rejects_mismatched_sweep_and_resumes_its_own_checkpoint(self):
        cfg = self.config('zo-sft', sizes=(5, 5, 5), arm='B')
        spec = dict(self.spec, classes=10)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            sweep, dest = Path(tmp)/'train/B', Path(tmp)/'confirm/B'
            pilot = study.run_experiment(sweep, spec, self.base, self.data, cfg, 12,
                                         [self.seed], 'completed', trainer=g2_lora.train_seed)

            def confirm():
                return study.run_experiment(dest, spec, self.base, self.data, cfg, 30, study.SEEDS,
                                            'completed', trainer=study.train_confirmation_seed)

            path = sweep/'report.json'
            path.write_text(json.dumps(dict(pilot, status='running')))
            with self.assertRaisesRegex(ValueError, 'completed two-epoch'):
                confirm()
            path.write_text(json.dumps(dict(pilot, config=dict(cfg, lr=1e-5))))
            with self.assertRaisesRegex(ValueError, 'matching'):
                confirm()
            rows = pilot['runs'][str(self.seed)]
            path.write_text(json.dumps(dict(pilot, runs={str(self.seed): rows[1:]})))
            with self.assertRaisesRegex(ValueError, 'Checkpoint differs'):
                confirm()
            self.assertFalse((dest/f'{self.seed}.pt').exists())
            path.write_text(json.dumps(pilot))
            step_fn = g2_lora.mezo_step

            def interrupt(*args):
                if args[5] == 15:
                    raise KeyboardInterrupt
                return step_fn(*args)

            with patch.object(g2_lora, 'mezo_step', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    confirm()
            self.assertEqual(json.loads((dest/'report.json').read_text())['status'], 'interrupted')
            sweep.rename(Path(tmp)/'archived')
            with patch.object(g2_lora, 'mezo_step', wraps=step_fn) as updates:
                self.assertEqual(confirm()['status'], 'completed')
            self.assertEqual(updates.call_args_list[0].args[5], 15)

    def test_confirmation_reports_sample_std_and_held_out_seed_mean(self):
        cfg = self.config('zo-pt', arm='D')
        runs = {str(seed): [dict(step=50010, top1=acc, loss=1., failures=[], new_failures=[],
                                 prompt_delta_l2=2., head_delta_l2=1.)]
                for seed, acc in zip(study.SEEDS, (.5, .6, .7))}
        report = dict(config=cfg, status='completed', target=50010, seeds=list(study.SEEDS), runs=runs)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'zo-pt'/'report.json'
            path.parent.mkdir()
            old = {key: [dict(step=50010, top1=.4)] for key in runs}
            path.write_text(json.dumps(dict(config=self.config('zo-pt'), runs=old)))
            with redirect_stdout(StringIO()) as out:
                study.confirmation_summary(report, 'zo-pt', Path(tmp))
            self.assertIn('Top-1 60.00% ± 10.00%', out.getvalue())
            self.assertIn('平均 Top-1 65.00%', out.getvalue())
            self.assertIn('较原学习率 +20.00 pp', out.getvalue())
            runs.pop(str(study.SEEDS[-1]))
            with redirect_stdout(StringIO()) as out:
                study.confirmation_summary(dict(report, status='running'), 'zo-pt', Path(tmp))
            self.assertIn('第 5 轮 | n=2', out.getvalue())
            self.assertNotIn('未参与选参', out.getvalue())
