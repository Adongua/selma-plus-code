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
                trainer = partial(study.train_seed, pilot_root=pilot.parent) if root == long else study.train_seed
                return study.run_experiment(root, self.spec, self.base, data, cfg, target,
                                            [study.SEED], 'pilot_only', trainer=trainer)

            train(pilot, 2)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                train(long, 5)
            train(pilot, 3)
            saved = {file: (pilot/file).read_bytes() for file in ('report.json', pt)}
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                study.import_pilot(pilot, dict(study.config(self.meta, 'cpu', 4, True),
                                               batch_size=3, eval_batch=3, interval=5, lr=.02),
                                   None, None, study.SEED)
            with patch.object(study, 'update', wraps=study.update) as advance:
                report = train(long, 5)
                self.assertEqual(report['pilot_step'], 3)
                self.assertEqual([call.args[3] for call in advance.call_args_list], [4, 5])
            for file, content in saved.items():
                self.assertEqual((pilot/file).read_bytes(), content)
            with patch.object(study, 'import_pilot', side_effect=AssertionError('stale restart')):
                report = train(long, 7)
                self.assertEqual(train(long, 5), report)
            train(direct, 7)
            a, b = [torch.load(root/pt, weights_only=True) for root in (direct, long)]
            for key in ('basis', 'delta'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['rows'][-1], b['rows'][-1])
            self.assertEqual([(r['step'], r['queries']) for r in b['rows']],
                             [(0, 0), (2, 10), (3, 15), (5, 25), (7, 35)])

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
