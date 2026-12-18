"""Paired prompt-only transfer, query counts and deterministic restart."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hattention.vit21k import StudentOps, classify
from training.model import fixture, forward
from . import g2_fot


class Batch:
    def __init__(self, x, labels):
        self.x, self.labels = x, labels
        self.indices = tuple(range(len(x)))

    def __len__(self):
        return len(self.x)

    def sample(self, i):
        return self.x[i], int(self.labels[i])

    def chunks(self, size):
        return zip(self.x.split(size), self.labels.split(size))


class PromptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/'report.json'
        (self.root/'probe.pt').write_bytes(b'probe')
        self.a = SimpleNamespace(output=self.root, device='cpu', batch_size=4, eval_batch_size=3)
        self.spec, params = fixture()
        self.spec['pre_ln_ffn'] = True
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.params = {k: v.float() for k, v in params.items()}
        x = torch.linspace(-.4, .4, 20*48).reshape(20, 3, 4, 4)
        y = torch.arange(20) % 3
        self.data = {f'party-{i}': Batch(x[i*5:i*5+5], y[i*5:i*5+5]) for i in range(3)}
        self.data['val'] = Batch(x[15:], y[15:])
        _, cls = classify(self.spec, StudentOps(self.params), x[15:])
        self.cache = dict(meta={'smoke': True}, val=(cls.double(), y[15:]),
                          weight=params['head.weight']*.1, bias=params['head.bias']*.1)

    def execute(self):
        with redirect_stdout(io.StringIO()):
            g2_fot.panel(self.a, self.spec, self.params, self.data, self.cache, self.path,
                         [2, 6], [20261107, 20261108])
        return json.loads(self.path.read_text())

    def test_paired_run_and_restart(self):
        params = {k: v.clone() for k, v in self.params.items()}
        with patch('fot_transfer.grid_fot.forward', wraps=forward) as call:
            result = self.execute()
            train = [c for c in call.call_args_list if not c.args[1].audit]
            self.assertEqual(len(train), 24)
            for plus, minus in zip(train[::2], train[1::2]):
                self.assertIs(plus.args[2], minus.args[2])
                self.assertEqual(plus.args[3].dtype, torch.float32)
                self.assertFalse(plus.args[3].equal(minus.args[3]))
                self.assertTrue(torch.equal(plus.args[1].params['head.weight'], self.cache['weight'].float()))
        for k in params:
            self.assertTrue(torch.equal(params[k], self.params[k]))
        for run in result['runs']:
            row = run['observations'][-1]
            self.assertEqual((row['samples'], row['queries']), (15, 12))
            self.assertGreater(row['prompt_rms'], 0.)
            v = row['validation']
            self.assertEqual(v['correct']-result['initial']['correct'],
                             v['wrong_to_correct']-v['correct_to_wrong'])
        partial = json.loads(self.path.read_text())
        partial['status'] = 'running'
        partial['runs'][1]['observations'].pop()
        self.path.write_text(json.dumps(partial))
        with patch.object(g2_fot, 'two_queries', wraps=g2_fot.two_queries) as queries:
            self.assertEqual(result, self.execute())
            self.assertEqual(queries.call_count, 4)
        (self.root/'probe.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.execute()

    def test_mismatched_reference_rejected(self):
        x, y = self.cache['val']
        self.cache['val'] = (x, (y+1) % 3)
        with self.assertRaisesRegex(ValueError, 'labels'):
            self.execute()
        self.assertFalse(self.path.exists())
