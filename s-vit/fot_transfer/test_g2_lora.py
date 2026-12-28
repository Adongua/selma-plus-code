"""CPU checks for the G2 LoRA baseline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from hattention.vit21k import StudentOps, classify
from training.model import fixture
from . import g2_lora as lora
from .test_g2_mezo import MiniImages


class LoRATests(unittest.TestCase):
    def setUp(self):
        self.spec, params = fixture()
        self.spec['pre_ln_ffn'] = True
        self.spec['blocks'][0]['gelu_mu'] = 2.
        self.base = {k: v.float() for k, v in params.items()}
        self.cfg = dict(device='cpu', meta=dict(smoke=False), rank=2, alpha=3.,
                        lr=1e-4, head_lr=1e-3, batch_size=4, eval_batch=4, steps_per_epoch=6)
        self.seed = lora.SEEDS[0]

    def test_adamw_scopes_and_same_initial_head(self):
        original = {k: v.clone() for k, v in self.base.items()}
        reference = lora.initialize_trainable(self.spec, self.cfg, self.seed)
        images = MiniImages(4)
        for method in ('sft', 'pt', 'lora-adamw'):
            cfg = dict(self.cfg, format=lora.FORMATS[method], weight_decay=.01,
                       meta=dict(residual_scale=.02))
            if method == 'pt':
                cfg.update(tokens=3, prompt_std=.05)
            params = lora.initialize_trainable(self.spec, cfg, self.seed, self.base)
            expected = {'sft': set(original), 'pt': {'head.weight', 'head.bias', 'prompt'},
                        'lora-adamw': set(reference)}
            self.assertEqual(set(params), expected[method])
            for k in ('head.weight', 'head.bias'):
                self.assertTrue(torch.equal(params[k], reference[k]))
            ops = lora.make_ops(self.base, params, cfg)
            optimizer = lora.adam(params, cfg)
            self.assertIsInstance(optimizer, torch.optim.AdamW)
            self.assertEqual([p['weight_decay'] for p in optimizer.param_groups], [.01, .01])
            logits, _ = lora.predict(self.spec, ops, images.x, cfg)
            F.cross_entropy(logits, images.y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()))
            optimizer.step()
            self.assertFalse(ops.penalties)
            torch.testing.assert_close(self.base, original, rtol=0, atol=0)

    def test_original_adamw_scopes_and_standard_ops(self):
        images = MiniImages(4)
        block = self.spec['blocks'][0]
        del block['gelu_mu']
        block['paths'] = ['softmax'] * 3
        ref = lora.initialize_trainable(self.spec, self.cfg, self.seed)
        for method, fmt in lora.ORIGINAL_FORMATS.items():
            cfg = dict(self.cfg, format=fmt, weight_decay=.01)
            if method == 'pt':
                cfg.update(tokens=3, prompt_std=.05)
            params = lora.initialize_trainable(self.spec, cfg, self.seed, self.base)
            self.assertEqual(set(params), {'sft': set(self.base), 'lora-adamw': set(ref),
                                          'pt': {'head.weight', 'head.bias', 'prompt'}}[method])
            torch.testing.assert_close(params['head.weight'], ref['head.weight'])
            ops = lora.make_ops(self.base, params, cfg)
            self.assertNotIsInstance(ops, StudentOps)
            q, k, v = torch.randn(3, 2, 3, 5, 2)
            torch.testing.assert_close(ops.attention(q, k, v, block, self.spec),
                                       F.scaled_dot_product_attention(q, k, v))
            torch.testing.assert_close(ops.gelu(q), F.gelu(q))
            x = torch.randn(4, 6) * .001
            torch.testing.assert_close(ops.norm(x, 'norm', 1e-6), F.layer_norm(x, (6,), eps=1e-6))
            logits, _ = lora.predict(self.spec, ops, images.x, cfg)
            F.cross_entropy(logits, images.y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in params.values()))
            lora.adam(params, cfg).step()
            self.assertIsNone(lora.evaluate(self.spec, self.base, params, images, cfg)['failures'])

    def test_original_cli_requires_one_source_and_first_order(self):
        args = ['--output', '.', '--archive', '.', '--splits', '.', '--original-checkpoint', 'a.npz']
        self.assertEqual(lora.parse_args(['sft', *args]).original_checkpoint, Path('a.npz'))
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                lora.parse_args(['mezo-pt', *args])
            with self.assertRaises(SystemExit):
                lora.parse_args(['pt', *args, '--student', '.'])

    def test_prompt_pair_mezo_uses_two_full_probes(self):
        cfg = dict(self.cfg, format=lora.PT_FORMAT, meta=dict(residual_scale=.02),
                   tokens=3, prompt_std=.05, sigma=.001)
        pt = lora.initialize_trainable(self.spec, cfg, self.seed, self.base)
        cfg['format'] = lora.MEZO_PT_FORMAT
        zo = lora.initialize_trainable(self.spec, cfg, self.seed, self.base)
        torch.testing.assert_close(pt, zo, rtol=0, atol=0)
        images = MiniImages(4)
        sampler = lora.Directions('mezo', self.seed, 1, 1)
        z = sampler.sample(zo, 1)
        with patch.object(lora, 'encode', wraps=lora.encode) as calls:
            stats = lora.mezo_step(self.spec, self.base, zo, cfg, sampler, 1, images.x, images.y)
        self.assertEqual(calls.call_count, 2)
        for sign, call in zip((1, -1), calls.call_args_list):
            self.assertIs(call.args[2], images.x)
            self.assertFalse(call.args[3].requires_grad)
            torch.testing.assert_close(call.args[3], (pt['prompt']+sign*.001*z['prompt'])*.02)
        for k in pt:
            rate = cfg['lr'] if k == 'prompt' else cfg['head_lr']
            torch.testing.assert_close(zo[k], pt[k]-rate*stats['coefficient']*z[k])

    @patch('fot_transfer.g2_lora.emit')
    @patch('fot_transfer.g2_lora.summary')
    def test_new_commands_smoke_resume_and_isolation(self, *_):
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(4)
        meta = dict(residual_scale=.02, smoke=False)
        with TemporaryDirectory() as tmp, patch.object(lora, 'prepare', return_value=(
                self.spec, self.base, data, meta)):
            args = ['--device', 'cpu', '--output', tmp, '--student', tmp, '--splits', tmp, '--archive', tmp]
            for method in ('sft', 'pt', 'mezo-pt', 'lora-adamw'):
                a = lora.parse_args([method+'-smoke', *args])
                lora.run(a)
                state = torch.load(Path(tmp)/(method+'-smoke-v1')/f'{self.seed}.pt', weights_only=True)
                cfg = state['config']
                self.assertEqual(cfg['format'], lora.FORMATS[method])
                self.assertEqual('adamw' in state, method != 'mezo-pt')
                self.assertEqual(state['rows'][-1]['queries'], 4 if method == 'mezo-pt' else 2)
                if method == 'sft':
                    self.assertEqual(cfg['lr'], 1e-5)
                snapshots = []
                for i, targets in enumerate(((2, 7), (7,))):
                    root = Path(tmp)/f'{method}-{i}'
                    root.mkdir()
                    report = dict(config=cfg, runs={})
                    for target in targets:
                        report['target'] = target
                        lora.train_seed(root, report, self.spec, self.base, data, self.seed)
                    snapshots.append(torch.load(root/f'{self.seed}.pt', weights_only=True))
                torch.testing.assert_close(snapshots[0]['trainable'], snapshots[1]['trainable'], atol=0, rtol=0)
                self.assertEqual(snapshots[0]['rows'][-1], snapshots[1]['rows'][-1])

    def test_zero_start_and_qv_only_training(self):
        params = lora.initialize_trainable(self.spec, self.cfg, self.seed)
        ops = lora.LoRAOps(self.base, params, self.cfg)
        images = MiniImages(8)
        x, y = images.x, images.y
        base = {k: v.clone() for k, v in self.base.items()}
        head = {k: v.detach().clone() for k, v in params.items() if k.startswith('head.')}
        plain = StudentOps({**base, **head})
        torch.testing.assert_close(classify(self.spec, ops, x)[0], classify(self.spec, plain, x)[0],
                                   rtol=0, atol=0)
        optimizer = lora.adam(params, self.cfg)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(classify(self.spec, ops, x)[0], y).backward()
            optimizer.step()
        self.assertFalse(ops.penalties)
        torch.testing.assert_close(base, self.base, atol=0, rtol=0)
        self.assertTrue(all(v.grad is None for v in self.base.values()))
        for key, value in params.items():
            self.assertGreater(value.grad.norm().item(), 0, key)
        self.assertFalse(torch.equal(head['head.weight'], params['head.weight']))
        q, k, v = base['b0.qkv.weight'].chunk(3)

        def delta(part):
            return (params[f'b0.{part}.B'] @ params[f'b0.{part}.A'])*1.5

        merged = torch.cat((q+delta('q'), k, v+delta('v')))
        tokens = x.reshape(len(x), -1, self.spec['dim'])
        expected = F.linear(tokens, merged, base['b0.qkv.bias'])
        actual = ops.linear(tokens, 'b0.qkv')
        torch.testing.assert_close(actual, expected)

    @patch('fot_transfer.g2_lora.emit')
    def test_resume_preserves_batch_order_and_adam(self, _):
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(3)
        with TemporaryDirectory() as tmp:
            direct, resumed = Path(tmp)/'direct', Path(tmp)/'resumed'
            direct.mkdir()
            resumed.mkdir()
            report = dict(config=self.cfg, target=2, runs={})
            lora.train_seed(resumed, report, self.spec, self.base, data, self.seed)
            report['target'] = 7
            for root, run in [(resumed, report), (direct, dict(config=self.cfg, target=7, runs={}))]:
                lora.train_seed(root, run, self.spec, self.base, data, self.seed)
            a, b = [torch.load(p/f'{self.seed}.pt', weights_only=True) for p in (direct, resumed)]
            self.assertEqual(a['rows'][-1], b['rows'][-1])
            self.assertEqual(a['rows'][-1]['train_samples'], 19)
            torch.testing.assert_close(a['trainable'], b['trainable'], rtol=0, atol=0)
            torch.testing.assert_close(a['adam']['state'], b['adam']['state'], rtol=0, atol=0)
            report['config'] = dict(self.cfg, lr=.1)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                lora.train_seed(resumed, report, self.spec, self.base, data, self.seed)

    def test_mezo_two_symmetric_queries_and_joint_sgd(self):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        trainable = lora.initialize_trainable(self.spec, cfg, self.seed)
        center = {k: v.detach().clone() for k, v in trainable.items()}
        frozen = {k: v.clone() for k, v in self.base.items()}
        images = MiniImages(8)
        sampler = lora.Directions('mezo', self.seed, 1, 1)
        z = sampler.sample(center, 1)
        losses = []

        def observe(spec, ops, x):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(x, images.x)
            sign = 1 if not losses else -1
            for k, v in center.items():
                torch.testing.assert_close(ops.params[k], v+sign*cfg['sigma']*z[k])
            logits, cls = classify(spec, ops, x)
            losses.append(F.cross_entropy(logits, images.y).item())
            return logits, cls

        with patch.object(lora, 'classify', side_effect=observe):
            stats = lora.mezo_step(self.spec, self.base, trainable, cfg, sampler, 1, images.x, images.y)
        self.assertEqual(len(losses), 2)
        self.assertEqual([stats['plus'], stats['minus']], losses)
        coefficient = (losses[0]-losses[1])/(2*cfg['sigma'])
        self.assertNotEqual(coefficient, 0.)
        for k, v in center.items():
            lr = cfg['head_lr'] if k.startswith('head.') else cfg['lr']
            torch.testing.assert_close(trainable[k], v-lr*coefficient*z[k], rtol=1e-5, atol=1e-9)
            self.assertFalse(torch.equal(trainable[k], v), k)
        torch.testing.assert_close(self.base, frozen, atol=0, rtol=0)

    def test_mezo_failed_second_query_keeps_center(self):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        sampler = lora.Directions('mezo', self.seed, 1, 1)
        params = lora.initialize_trainable(self.spec, cfg, self.seed)
        center = {k: v.detach().clone() for k, v in params.items()}
        images = MiniImages(5)
        with patch.object(lora, 'classify', side_effect=[(torch.zeros(5, 3), None),
                                                        (torch.full((5, 3), float('nan')), None)]):
            with self.assertRaisesRegex(ArithmeticError, 'coefficient'):
                lora.mezo_step(self.spec, self.base, params, cfg, sampler, 1, images.x, images.y)
        torch.testing.assert_close(params, center, atol=0, rtol=0)

    @patch('fot_transfer.g2_lora.emit')
    @patch('fot_transfer.g2_lora.adam', side_effect=AssertionError('unexpected Adam'))
    def test_mezo_resume_across_epoch(self, *_):
        cfg = dict(self.cfg, format=lora.MEZO_FORMAT, sigma=.001)
        data = {f'party-{i}': MiniImages(i) for i in range(3)}
        data['val'] = MiniImages(3)
        with TemporaryDirectory() as tmp:
            results = []
            for targets in ((2, 7), (7,)):
                root = Path(tmp)/str(targets[0])
                root.mkdir()
                report = dict(config=cfg, runs={})
                for target in targets:
                    report['target'] = target
                    lora.train_seed(root, report, self.spec, self.base, data, self.seed)
                state = torch.load(root/f'{self.seed}.pt', weights_only=True)
                self.assertNotIn('adam', state)
                self.assertEqual(state['rows'][-1]['queries'], 14)
                self.assertEqual(state['rows'][-1]['train_samples'], 19)
                results.append(state)
            self.assertEqual(results[0]['rows'][-1], results[1]['rows'][-1])
            torch.testing.assert_close(results[0]['trainable'], results[1]['trainable'], rtol=0, atol=0)
            report['config'] = dict(cfg, sigma=.002)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                lora.train_seed(root, report, self.spec, self.base, data, self.seed)
