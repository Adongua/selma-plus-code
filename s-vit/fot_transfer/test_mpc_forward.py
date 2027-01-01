"""Public CPU checks for the one-pass MPC benchmark."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .mpc_forward import ARMS, launch, summary


class ForwardTests(unittest.TestCase):
    def test_three_separate_passes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = SimpleNamespace(mode='fixture', model='fixture', dataset='fixture', batch_size=4)
            rows = {}
            for a.arm in ARMS:
                a.path = root/a.arm/'report.json'
                launch(a)
                row = rows[a.arm] = json.loads(a.path.read_text())
                self.assertEqual(row['status'], 'completed')
                self.assertEqual(row['forward_passes'], 1)
                self.assertEqual(row['range_checks'], a.arm == 'checked')
                costs = row['costs']
                self.assertEqual(costs['total']['online_est_bytes'],
                                 sum(costs[k]['online_est_bytes'] for k in ('input', 'model', 'output')))
            main = rows['core']
            checked = rows['checked']
            self.assertEqual(main['checks'], 0)
            self.assertEqual(checked['checks'], 15)
            self.assertLess(abs(main['public_ce'] - checked['public_ce']), .001)
            extra = checked['costs']['total']['online_est_bytes'] - main['costs']['total']['online_est_bytes']
            self.assertGreater(extra, 0)
            self.assertEqual(extra, checked['costs']['checks_in_model']['online_est_bytes'])
            self.assertNotIn('original / core', summary(root))
            # The same reports also exercise the production formatting and mismatch guards.
            for arm, row in rows.items():
                row['dataset'] = 'mock'
                (root/arm/'report.json').write_text(json.dumps(row))
            self.assertIn('original / core', summary(root))
            self.assertIn('original / checked', summary(root))
            checked['source'] = {'fixture': 'other'}
            (root/'checked'/'report.json').write_text(json.dumps(checked))
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                summary(root)
            main['batch'] = {'public_indices': [4, 3, 2, 1]}
            (root/'core'/'report.json').write_text(json.dumps(main))
            with self.assertRaisesRegex(ValueError, 'batch'):
                summary(root)

    def test_running_or_completed_directory_is_never_overwritten(self):
        with TemporaryDirectory() as tmp:
            a = SimpleNamespace(path=Path(tmp)/'core'/'report.json')
            a.path.parent.mkdir()
            self.assertIn('未运行', summary(Path(tmp)))
            for status in ('loading', 'measuring', 'failed'):
                a.path.write_text(json.dumps(dict(status=status)))
                with self.assertRaises(FileExistsError):
                    launch(a)
                self.assertIn(status, summary(Path(tmp)))
            a.path.write_text('{"status":"completed"}')
            launch(a)
            self.assertEqual(a.path.read_text(), '{"status":"completed"}')
