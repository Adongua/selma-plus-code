"""CPU checks for matched ZO-Muon budgets with the repository's ViT optimizer."""
from contextlib import redirect_stdout
from functools import partial
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.model import fixture
from . import g2_cifar100_muon as study
from .test_cifar100_mezo import parties


class MuonTests(unittest.TestCase):
    def setUp(self):
        self.spec, params = fixture()
        self.spec.update(pre_ln_ffn=True)
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.base = {k: v.float() for k, v in params.items()}
        for name in ('head.weight', 'head.bias'):
            self.base[name].zero_()
        self.meta = dict(residual_scale=.02, smoke=False)

    def test_budgets_and_schedule(self):
        self.assertEqual(study.schedule(study.QS), [
            (1, 100), (4, 100), (8, 100), (16, 100), (8, 170), (4, 306), (1, 765)])
        self.assertEqual(study.schedule([16, 1], True), [(16, 1), (1, 1)])
        for q in study.QS:
            updates, steps = study.targets(q)
            self.assertEqual(updates, 100)
            self.assertEqual(steps*(q+1), 1530)

    def test_extended_schedule(self):
        self.assertEqual(study.schedule(study.RUN_QS, extended=True), [
            (4, 1000), (8, 1000), (16, 1000), (8, 1700), (4, 3060)])
        self.assertEqual(study.targets(16, True), (1000, 900))
        additional = 0
        for q in study.RUN_QS:
            steps = study.targets(q, True)
            self.assertEqual(steps[1]*(q+1), 15300)
            additional += (max(steps)-max(study.targets(q)))*(q+1)
        self.assertEqual(additional, 42840)

    @patch.object(study, 'UPDATES', 2)
    @patch.object(study, 'BUDGET', 15)
    @patch.object(study, 'RUN_UPDATES', 5)
    @patch.object(study, 'RUN_BUDGET', 35)
    def test_extended_import_is_read_only_and_restarts_from_own_state(self):
        self.spec['stride'] = [222, 222]
        data = parties()
        data['val'] = data['party-0']
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            top = Path(tmp)
            pilot = top/'pilot'/'q4'
            long = top/'run'/'q4'
            direct = top/'direct'/'q4'
            pt = f'{study.SEED}.pt'

            def train(root, target):
                cfg = dict(study.config(self.meta, 'cpu', 4, extended=root != pilot),
                           batch_size=3, eval_batch=3, interval=5)
                trainer = partial(study.train_seed, previous_root=pilot.parent) if root == long else study.train_seed
                return study.run_experiment(root, self.spec, self.base, data, cfg, target,
                                            [study.SEED], 'pilot_only', trainer=trainer)

            train(pilot, 2)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                train(long, 5)
            train(pilot, 3)
            saved = {file: (pilot/file).read_bytes() for file in ('report.json', pt)}
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                study.import_previous(pilot, dict(study.config(self.meta, 'cpu', 4, True),
                                                  batch_size=3, eval_batch=3, interval=5, lr=.02),
                                      None, None, study.SEED)
            with patch.object(study, 'update', wraps=study.update) as advance:
                report = train(long, 5)
                self.assertEqual(report['pilot_step'], 3)
                self.assertEqual([call.args[3] for call in advance.call_args_list], [4, 5])
            for file, content in saved.items():
                self.assertEqual((pilot/file).read_bytes(), content)
            with patch.object(study, 'import_previous', side_effect=AssertionError('stale restart')):
                report = train(long, 7)
                self.assertEqual(train(long, 5), report)
            train(direct, 7)
            a, b = [torch.load(root/pt, weights_only=True) for root in (direct, long)]
            for key in ('basis', 'delta'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['rows'][-1], b['rows'][-1])
            self.assertEqual([(r['step'], r['queries']) for r in b['rows']],
                             [(0, 0), (2, 10), (3, 15), (5, 25), (7, 35)])

    def test_continuation_budgets_and_paired_summary(self):
        self.assertEqual(study.extend_schedule(study.EXTEND_QS),
                         [(8, 3400), (16, 1800), (8, 6800), (16, 3600)])
        self.assertEqual(study.extend_schedule([16]), [(16, 1800), (16, 3600)])
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as captured:
            root = Path(tmp)
            for q in study.EXTEND_QS:
                cfg = study.extension_config(self.meta, 'cpu', q)
                rows = []
                for queries, score in [(0, .01), (15300, .48 if q == 16 else .4458),
                                       (30600, .51), (61200, .62)]:
                    step = queries//(q+1)
                    rows.append(dict(step=step, samples=5000, top1=score, loss=4., queries=queries,
                                     train_samples=step*256, failures=[], new_failures=[]))
                if q == 16:
                    rows.insert(2, dict(rows[1], step=1000, queries=17000, train_samples=256000, top1=.4982))
                path = root/f'q{q}'/'report.json'
                path.parent.mkdir()
                path.write_text(json.dumps(dict(config=cfg, status='completed', runs={str(study.SEED): rows})))
            study.summary(root, study.EXTEND_QS, 'extend')
            text = captured.getvalue()
            self.assertIn('+3.42 pp', text)
            self.assertNotIn('49.82%', text)
            for budget in (15300, 30600, 61200):
                self.assertIn(f'等查询预算 {budget}', text)
                self.assertEqual(text.count(f'| {budget} 次'), 2)

    @patch.object(study, 'RUN_UPDATES', 3)
    @patch.object(study, 'RUN_BUDGET', 34)
    @patch.object(study, 'EXTEND_BUDGETS', (68, 119))
    def test_continuation_requires_run_and_preserves_its_checkpoint(self):
        self.spec['stride'] = [222, 222]
        data = parties()
        data['val'] = data['party-0']
        seed = study.SEED
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp)/'run'/'q16'
            dest = Path(tmp)/'extend'/'q16'
            direct = Path(tmp)/'direct'
            original = dict(study.config(self.meta, 'cpu', 16, True), batch_size=3, interval=5)
            cfg = dict(study.extension_config(self.meta, 'cpu', 16), batch_size=3, interval=5)
            trainer = partial(study.train_seed, previous_root=source.parent)

            def train(root, settings, target, worker=study.train_seed):
                return study.run_experiment(root, self.spec, self.base, data, settings, target,
                                            [seed], 'completed', trainer=worker)

            with self.assertRaises(FileNotFoundError):
                train(dest, cfg, 4, trainer)
            train(source, original, 3)
            saved = {p: p.read_bytes() for p in source.iterdir()}
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                study.import_previous(source, dict(cfg, sigma=.1), None, None, seed)
            with patch.object(study, 'update', wraps=study.update) as advance:
                report = train(dest, cfg, 4, trainer)
                self.assertEqual(report['run_step'], 3)
                self.assertEqual([call.args[3] for call in advance.call_args_list], [4])
            with patch.object(study, 'import_previous', side_effect=AssertionError('stale import')):
                train(dest, cfg, 7, trainer)
            train(direct, cfg, 7)
            a, b = [torch.load(root/f'{seed}.pt', weights_only=True) for root in (direct, dest)]
            for key in ('delta', 'basis'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual([r['queries'] for r in b['rows']], [0, 34, 51, 68, 119])
            self.assertEqual(a['rows'][-1], b['rows'][-1])
            for path, contents in saved.items():
                self.assertEqual(path.read_bytes(), contents)

    def test_real_optimizer_counts_and_paired_probes(self):
        x = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(37))
        y = torch.tensor([1, 0])
        before = {k: v.clone() for k, v in self.base.items()}
        previous = []
        for q in study.QS:
            cfg = study.config(self.meta, 'cpu', q)
            model = study.Student(self.spec, self.base, cfg)
            opt = study.optimizer(model, cfg)
            self.assertAlmostEqual(model.gains['b0.fc2.weight'], .02/.75)
            self.assertAlmostEqual(model.gains['b0.fc1.weight'], .75)
            probes = []

            def trace(student, batch):
                self.assertIs(batch[0], x)
                self.assertIs(batch[1], y)
                self.assertFalse(torch.is_grad_enabled())
                probes.append(student.weights()['head.weight'].clone())

            model.register_forward_pre_hook(trace)
            study.update(model, opt, study.SEED, 1, x, y)
            self.assertEqual(len(probes), q+1)
            self.assertEqual(model.queries, q+1)
            self.assertEqual(probes[0].count_nonzero(), 0)
            self.assertTrue(all(t.count_nonzero() > 0 for t in probes[1:]))
            torch.testing.assert_close(probes[:len(previous)], previous, rtol=0, atol=0)
            previous = probes
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertFalse(opt.saved_u)
            self.assertTrue(all(x > 0 for x in study.delta_norms(model.weights(), self.base).values()))
            torch.testing.assert_close(self.base, before, rtol=0, atol=0)

    def test_resume_preserves_projection_and_refresh(self):
        self.spec['stride'] = [222, 222]
        data = parties()
        data['val'] = data['party-0']
        cfg = dict(study.config(self.meta, 'cpu', 4), batch_size=3, eval_batch=3, interval=4)

        def train(root, target):
            return study.run_experiment(root, self.spec, self.base, data, cfg, target, [study.SEED],
                                        'pilot_only', trainer=study.train_seed)

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            direct, resumed = Path(tmp)/'direct', Path(tmp)/'resumed'
            train(direct, 5)
            train(resumed, 2)
            torch.manual_seed(713)
            report = train(resumed, 5)
            self.assertEqual(train(resumed, 2), report)
            self.assertEqual(report['runs'][str(study.SEED)][-1]['queries'], 25)
            a, b = [torch.load(root/f'{study.SEED}.pt', weights_only=True) for root in (direct, resumed)]
            for key in ('basis', 'delta'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['rows'][-1], b['rows'][-1])

    def test_budget_before_equal_step_and_summary(self):
        self.spec['stride'] = [222, 222]
        data = parties()
        data['val'] = data['party-0']
        with TemporaryDirectory() as tmp, patch.object(study, 'UPDATES', 3), \
                patch.object(study, 'BUDGET', 34), redirect_stdout(io.StringIO()) as captured:
            root = Path(tmp)
            cfg = dict(study.config(self.meta, 'cpu', 16), batch_size=3)
            report = study.run_experiment(root/'q16', self.spec, self.base, data, cfg, 3,
                                          [study.SEED], 'pilot_only', trainer=study.train_seed)
            rows = report['runs'][str(study.SEED)]
            self.assertEqual([(r['step'], r['queries']) for r in rows], [(0, 0), (2, 34), (3, 51)])
            path = root/'q16'/'report.json'
            with self.assertRaises(ValueError):
                study.summary(root, [16])  # a toy split must not enter a real comparison
            for row in rows:
                row['samples'] = 5000
            path.write_text(json.dumps(report))
            study.summary(root, [16])
            self.assertIn('  3 步 |   51 次', captured.getvalue())
            self.assertIn('  2 步 |   34 次', captured.getvalue())
            rows[1]['queries'] = 33
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                study.summary(root, [16])


if __name__ == '__main__':
    unittest.main()
