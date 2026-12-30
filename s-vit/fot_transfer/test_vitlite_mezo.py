"""Check the ViTLite MeZO experiment against the matching LP and direct training."""
from contextlib import redirect_stdout
from io import StringIO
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

    def config(self, method, classes=10, sizes=(13334, 13333, 13333)):
        args = SimpleNamespace(stage='pilot', method=method, dataset=f'cifar{classes}',
                               device='cpu', eval_batch=4)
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
