import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .g2_baselines import launch
from .g2_table import collect, read_row


def cost(seconds):
    return dict(online_est_s=seconds, online_est_bytes=seconds*10**9)


def report():
    return dict(status='completed', mode='full', dataset='tiny-imagenet', owner=1, seed=20261107,
                lr=.001, epsilon=.01, device='cuda', batch_size=4, encode_batch=4, provider='TFP',
                public_fixed_batch=True, secure_backbone=True, backbone_range_checks=True,
                spec=dict(dim=768, classes=200, image_shape=[3,224,224], patches=196,
                          fixture=False, blocks=[{}]*12, layers=12, heads=12),
                source=dict(public_indices=[1,2,3,4], split_sha256='test', student_sha256='test'),
                betas=[.9,.999], head_bits=24, feature_bits=17,
                setup=dict(backbone_and_input=cost(50), model_share=cost(17)),
                warmup=1, steps=[dict(forward=cost(i), head_gradient=cost(2), optimizer=cost(4),
                                      total=cost(i+5)) for i in range(1,7)])


class TableTests(unittest.TestCase):
    def test_uncached_and_first(self):
        r = report()
        self.assertEqual(read_row('full-tiny-imagenet', r), list(map(cost, [54,2,4,59])))
        self.assertEqual(read_row('full-tiny-imagenet', r, True), list(map(cost, [51,2,4,56])))
        with self.assertRaises(ValueError):
            read_row('full-ttp-tiny-imagenet', r)

    def test_one_step_and_partial_table(self):
        r = report()
        pt = dict(r, method='pt', warmup=0, trainable_parameters=150528, adam_chunk=100,
                  precision_bits=20, steps=[dict(forward=cost(4), backward=cost(6),
                                                optimizer=cost(2), total=cost(11))])
        with TemporaryDirectory() as td:
            root = Path(td)
            for key, row in [('pt', pt), ('full-tiny-imagenet', r)]:
                (root/key).mkdir()
                (root/key/'report.json').write_text(json.dumps(row))
            md = collect(root)
            self.assertIn('Prompt Tuning | 4.000 | 4.000000', md)
            self.assertIn('FoT+TTP | --', md)
            self.assertIn('59.000000', (root/'table.tex').read_text())
            self.assertIn('56.000000', (root/'first-step.tex').read_text())
            pt['source']['public_indices'] = [1,2,3,5]
            (root/'pt/report.json').write_text(json.dumps(pt))
            with self.assertRaisesRegex(ValueError, 'indices'):
                collect(root)
        pt['steps'] *= 2
        with self.assertRaises(ValueError):
            read_row('pt', pt)

    def test_three_party_baselines(self):
        with TemporaryDirectory() as td:
            for method in ('pt', 'sft'):
                path = Path(td)/method
                launch(SimpleNamespace(method=method, dataset='fixture', mode='fixture',
                                       batch_size=4, device='cpu', chunk=192, output=path))
                r = json.loads((path/'report.json').read_text())
                self.assertEqual(r['status'], 'completed')
                self.assertEqual(len(r['steps']), 1)
                self.assertEqual(r['warmup'], 0)
                self.assertEqual(r['trainable_parameters'], 16 if method == 'pt' else 271)
                self.assertEqual(r['numerical_failures'], [])
                for stage in ('forward', 'backward', 'optimizer'):
                    self.assertGreater(r['steps'][0][stage]['online_est_bytes'], 0)

    def test_trusted_adam(self):
        import torch
        from .g2_mpc import CONFIG
        from .g2_trusted_head import HeadAdam
        helper = HeadAdam(CONFIG)
        parameter = torch.ones(3, 7, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([parameter], lr=CONFIG.lr, eps=CONFIG.epsilon,
                                     betas=(CONFIG.beta1, CONFIG.beta2))
        gen = torch.Generator().manual_seed(28)
        for _ in range(6):
            before = parameter.detach().clone()
            parameter.grad = torch.randn(3, 7, generator=gen, dtype=parameter.dtype)
            optimizer.step()
            torch.testing.assert_close(before-parameter, helper.decrement(parameter.grad),
                                       rtol=1e-10, atol=1e-14)

    def test_public_fixture_with_helper(self):
        from .g2_trusted_head import launch as trusted
        with TemporaryDirectory() as td:
            a = SimpleNamespace(mode='fixture', batch_size=4, encode_batch=4, device='cpu',
                                output=Path(td), steps=3, warmup=1)
            trusted((a.output/'store').as_uri(), a)
            r = json.loads((a.output/'report.json').read_text())
            self.assertTrue(r['trusted_head'])
            self.assertEqual(r['decreasing_steps'], 3)
            self.assertLess(r['max_ce_gap'], .001)
            n = r['spec']['classes']*(r['spec']['dim']+1)
            for costs in r['steps']:
                op = costs['optimizer']
                self.assertEqual(op['ttp_upload_bytes'], n*8*3)
                self.assertEqual(op['ttp_download_bytes'], n*8*3)
                self.assertEqual(op['online_est_bytes'], n*8*6)
                self.assertEqual(costs['total']['online_est_bytes'],
                                 sum(costs[k]['online_est_bytes'] for k in ('forward','head_gradient','optimizer')))
