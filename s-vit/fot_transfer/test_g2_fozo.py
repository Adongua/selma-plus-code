"""Offline checks for paired random-head and prompt-token transfer."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hattention.reference import grouped_hattention, mixer_attention
from hattention.vit21k import StudentOps, classify
from training.model import fixture
from . import g2_fozo as fx
from .test_g2_fot import Batch
from .vit21k_head_zo import head_step


class JointTests(unittest.TestCase):
    def setUp(self):
        self.spec, params = fixture()
        self.spec['pre_ln_ffn'] = True
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.params = {k: v.float() for k, v in params.items()}
        self.x = torch.linspace(-.5, .5, 20*48).reshape(20, 3, 4, 4)
        self.y = torch.arange(20) % 3
        self.cfg = dict(tokens=3, head_std=.001, prompt_std=.001,
                        head_sigma=.001, prompt_sigma=.0002,
                        head_lr=.0001, prompt_lr=.0000004, lozo_rank=4, lozo_interval=100)

    def test_mixer_and_original_g2_forward(self):
        v = torch.arange(8.).view(1, 1, 8, 1)
        out = grouped_hattention(v, v, v, ['mixer'], patch_grid=(2, 2), prompt_tokens=3)
        self.assertTrue(torch.equal(out[:, :, :4], v[:, :, :4]))
        self.assertTrue(torch.equal(out[:, :, 4:], mixer_attention(v[:, :, 4:], (2, 2), False)))
        ops = StudentOps(self.params)
        _, reference = classify(self.spec, ops, self.x)
        self.assertTrue(torch.equal(reference, fx.encode(self.spec, ops, self.x)))
        with self.assertRaisesRegex(ValueError, 'prompt count'):
            fx.encode(self.spec, ops, self.x, torch.zeros(3, 6))

    def test_same_start_shared_probe_and_two_full_forwards(self):
        states = fx.initialize(self.spec, self.cfg, 17, 'cpu')
        samplers = fx.make_samplers(17, self.cfg)
        ref = fx.initialize(self.spec, self.cfg, 17, 'cpu')
        for k in ('weight', 'bias'):
            self.assertTrue(torch.equal(states['lozo_head'][k], states['fozo_joint'][k]))
            self.assertTrue(torch.equal(states['fozo_head'][k], states['fozo_joint'][k]))
        saved = {k: v.clone() for k, v in self.params.items()}
        ops = StudentOps(self.params), StudentOps(self.params, prompt_tokens=3)
        x, y = self.x[:4], self.y[:4]
        with patch.object(fx, 'encode', wraps=fx.encode) as predict, patch.object(
                fx, 'linear', wraps=fx.linear) as call:
            changes = fx.paired_step(self.spec, ops, states, samplers, x, y, self.cfg, 1)
        self.assertEqual(predict.call_count, 3)
        self.assertEqual(call.call_count, 6)
        self.assertTrue(all(c.args[2] is x for c in predict.call_args_list))
        for i in (2, 3):
            for key in ('weight', 'bias'):
                self.assertTrue(torch.equal(call.call_args_list[i].args[0][key],
                                            call.call_args_list[i+2].args[0][key]))
        for name, sampler in zip(fx.ARMS[:2], fx.make_samplers(17, self.cfg)):
            head_step(ref[name], fx.encode(self.spec, ops[0], x), y, sampler, 1, .001, .0001)
            for key in ('weight', 'bias'):
                torch.testing.assert_close(states[name][key], ref[name][key])
        prompt = ref['fozo_joint']['prompt']
        u = fx.make_samplers(17, self.cfg)[2].sample({'prompt': prompt}, 1)['prompt']
        expected = prompt - .0000004 * changes['fozo_joint'] / .0004 * u
        torch.testing.assert_close(states['fozo_joint']['prompt'], expected, atol=1e-9, rtol=1e-6)
        self.assertFalse(torch.equal(states['fozo_joint']['prompt'], prompt))
        self.assertTrue(all(torch.equal(self.params[k], v) for k, v in saved.items()))

    def test_disjoint_stream_resume_and_no_probe(self):
        data = {f'party-{i}': Batch(self.x[i*5:i*5+5], self.y[i*5:i*5+5]) for i in range(3)}
        data['val'] = Batch(self.x[15:], self.y[15:])
        args = SimpleNamespace(stage='fozo', dataset='cifar10', batch_size=4, eval_batch=3, device='cpu', epochs=2)
        self.params['head.weight'].fill_(float('nan'))
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            def execute():
                fx.panel(root, args, self.spec, self.params, data, dict(residual_scale=.02))
                return json.loads((root/'report.json').read_text())
            report = execute()
            self.assertEqual(report['status'], 'completed')
            for run in report['runs']:
                first, middle, final = run['observations']
                self.assertEqual(first['scores']['fozo_head'], first['scores']['lozo_head'])
                self.assertEqual((middle['samples'], final['samples']), (15, 30))
                self.assertEqual(final['joint_backbone_calls'], 24)
                self.assertGreater(final['prompt_delta_l2'], 0)
                self.assertEqual(final['scores']['fozo_joint']['correct']-final['scores']['fozo_head']['correct'],
                                 final['wrong_to_correct']-final['correct_to_wrong'])
            report['status'] = 'running'
            missing = report['runs'][0]['observations'].pop()
            (root/'report.json').write_text(json.dumps(report))
            with patch.object(fx, 'paired_step', wraps=fx.paired_step) as step:
                resumed = execute()
            self.assertEqual(step.call_count, 6)
            self.assertEqual(resumed['runs'][0]['observations'][-1]['scores'], missing['scores'])
            args.batch_size = 3
            with self.assertRaisesRegex(ValueError, 'different inputs'):
                execute()
