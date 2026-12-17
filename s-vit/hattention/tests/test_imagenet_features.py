"""Small CPU tests for paired ImageNet distillation without network or weights."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hattention.distill_imagenet import check_probe, trainable_parameters
from hattention.imagenet_comparison import summarize
from hattention.imagenet_data import write_json
from hattention.imagenet_features import TAPS, feature_objective, token_loss
from hattention.vit21k import StudentOps, classify
from training.model import fixture


class FeatureTests(unittest.TestCase):
    def test_token_weighting(self):
        x = torch.tensor([[[0., 1.]]*5])
        same = token_loss(x, x)
        cls = x.clone()
        cls[:, 0] *= -1
        self.assertEqual(same.item(), 0.)
        torch.testing.assert_close(token_loss(cls, x), token_loss(-cls, x))
        self.assertGreater(token_loss(cls, x).item(), 1.)

    def test_teacher_no_grad_and_head_unused(self):
        spec, params = fixture()
        spec['blocks'] *= 12
        spec['pre_ln_ffn'] = True
        for i in range(1, 12):
            params.update({f'b{i}.'+k[3:]: p.clone() for k, p in params.items() if k.startswith('b0.')})
        trainable = trainable_parameters(params, True)
        self.assertNotIn('head.weight', trainable)
        self.assertNotIn('head.bias', trainable)
        images = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        teacher_param = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
        encoder = SimpleNamespace(layer=[lambda x: (x*1.01, None)]*12, encoder_norm=nn.Identity())
        teacher = SimpleNamespace(training=False, embeddings=lambda _: teacher_param, encoder=encoder)
        ops = StudentOps(params)
        with torch.no_grad():
            _, cls = classify(spec, ops, images)
        # No head is even present in the feature-only training forward.
        del params['head.weight'], params['head.bias']
        loss, parts = feature_objective(teacher, spec, ops, images)
        self.assertEqual(len(parts), len(TAPS)+1)
        torch.testing.assert_close(parts[-1], (cls-teacher_param[:, 0]*1.01**12).square().mean())
        loss.backward()
        self.assertIsNone(teacher_param.grad)
        for key in ('conv.weight', 'b3.proj.weight', 'b7.proj.weight', 'b11.proj.weight', 'norm.weight'):
            self.assertGreater(params[key].grad.norm().item(), 0)

    def test_frozen_supervised_probe(self):
        spec, params = fixture()
        head = {k: params['head.'+k].clone() for k in ('weight', 'bias')}
        trainable = trainable_parameters(params, True)
        optimizer = torch.optim.AdamW(trainable.values(), lr=.001)
        images = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        logits, _ = classify(spec, StudentOps(params), images)
        nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        optimizer.step()
        check_probe(params, head)
        self.assertIsNone(params['head.weight'].grad)
        self.assertGreater(params['cls'].grad.norm().item(), 0.)
        self.assertIn('head.weight', trainable_parameters(params, False))
        head['bias'].add_(1)
        with self.assertRaisesRegex(ValueError, 'frozen probe'):
            check_probe(params, head)

    def test_summary_checks_shared_head(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
            root = Path(tmp)/'train'
            root.mkdir()
            (root/'teacher.pt').write_bytes(b'new')
            write_json(root/'teacher.json', dict(selected={}, source={}))
            branch = root.with_name('train-feature')
            branch.mkdir()
            write_json(branch/'source.json', dict(comparison=dict(mode='feature', frozen_head=True,
                                                                   probe_sha256='old')))
            with self.assertRaisesRegex(ValueError, 'shared head'):
                summarize(root)

    def test_summary_compares_only_checked_students(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print') as output:
            root = Path(tmp)/'train'
            root.mkdir()
            (root/'teacher.pt').write_bytes(b'probe')
            source = dict(selection=5000, validation=6000)
            write_json(root/'teacher.json', dict(selected=dict(samples=5000, top1=.8), source=source))
            for mode, top1 in [('supervised', .7), ('feature', .72)]:
                branch = root.with_name('train-'+mode)
                branch.mkdir()
                meta = dict(source, comparison=dict(mode=mode, frozen_head=True,
                            probe_sha256=hashlib.sha256(b'probe').hexdigest()))
                write_json(branch/'source.json', meta)
                val = dict(samples=6000, top1=top1, loss=1.)
                report = dict(source=meta, status='plaintext_checked',
                              audit=dict(val=val, val_q17_inputs_weights=val, failures={}))
                write_json(branch/'report.json', report)
            summarize(root)
            self.assertIn('+2.00 pp', output.call_args.args[0])
            report['status'] = 'range_failure'
            write_json(branch/'report.json', report)
            output.reset_mock()
            summarize(root)
            self.assertNotIn('feature - supervised', str(output.call_args_list))
