"""Public synthetic tests. Only this fixture opens the optimizer results for comparison."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as mp

from hattention.experimental_crypten_truncation import experimental_truncation
from training.secure import open_to
from . import escort_table as table
from .escort_muon import Directions, SIGMA
from .escort_step import launch
from .g2_mpc import SEED, OWNER


def compare_muon(rank, url):
    os.environ.update(RANK=str(rank), WORLD_SIZE='3', RENDEZVOUS=url, DISTRIBUTED_BACKEND='gloo')
    import crypten
    crypten.init()
    try:
        with experimental_truncation('carry_save'), crypten.no_grad():
            def share(value, shape, bits, src):
                if rank != src:
                    value = torch.zeros(shape, dtype=torch.double)
                return crypten.cryptensor(value, src=src, precision=bits)

            for q in (8, 16):
                shapes = {'conv.weight': (7, 3, 2, 2), 'head.weight': (70, 5),
                          'head.bias': (70,), 'prompt': (3, 6)}
                weights = {k: share(torch.zeros(s), s, 24 if k.startswith('head.') else 17, 0)
                           for k, s in shapes.items()}
                directions = Directions(weights, q, .75, 'cpu')
                for i in range(q):
                    dirs = directions.probe(weights, i)
                    if i == 0:
                        value = open_to(dirs['prompt'], OWNER)
                        if rank == OWNER:
                            u = directions.basis['prompt'] @ directions.noise['prompt'][i]
                            torch.testing.assert_close(value, .75*SIGMA*u.double(), atol=4e-6, rtol=0)
                slopes = torch.linspace(-2, 3, q, dtype=torch.double)
                losses = [torch.tensor(5.)]+list(5+slopes*SIGMA) if rank == OWNER else []
                reference = {}
                for name, shape in shapes.items():
                    u = torch.stack(directions.noise[name]).double()
                    x = torch.einsum('i,i...->...', slopes, u)/q
                    if len(shape) == 1:
                        reference[name] = -1.e-4*x
                        continue
                    x = x/(x.norm()+1.e-7)
                    transposed = x.shape[0] > x.shape[1]
                    if transposed:
                        x = x.T
                    for _ in range(5):
                        a = x@x.T
                        x = 3.4445*x + (-4.775*a+2.0315*a@a)@x
                    change = directions.basis[name].double()@(x.T if transposed else x)
                    reference[name] = -.01*directions.gain[name]*change.reshape(shape)
                directions.update(weights, losses, rank, share)
                for name, value in weights.items():
                    actual = open_to(value, OWNER)
                    if rank == OWNER:
                        torch.testing.assert_close(actual, reference[name], atol=3.e-5, rtol=0)
                    else:
                        assert actual is None
    finally:
        crypten.uninit()


def fake_report(method, q, repeat):
    def cost(n):
        return dict(wall_s=n*2, online_est_s=n, total_bytes=n*2000, online_est_bytes=n*1000)
    bwd = 0 if q else 1
    step = dict(forward=cost(repeat), backward=cost(bwd), optimizer=cost(2),
                total=cost(repeat+2+bwd))
    return dict(status='completed', study=table.STUDY, method=method, q=q, repeat=repeat,
                seed=SEED, owner=OWNER, batch_size=4, device='cuda', dataset='tiny-imagenet',
                spec=dict(dim=768, patches=196, classes=200, image_shape=[3,224,224],
                          layers=12, fixture=False), target_steps=1, warmup=0, steps=[step],
                forward_passes=q+1, finished_forwards=q+1, trainable_parameters=table.COUNTS[method],
                source=dict(public_indices=[1,2,3,4], split_sha256='abc'),
                student=dict(student_sha256='test'), checkpoint_sha256='test', adam_chunk=2**21,
                provider='TFP', backend='gloo', truncation='carry_save', torch_version='test',
                gpu_names=['gpu']*3, visible_devices='0,1,2', public_ce=5.3, numerical_failures=[],
                precision_bits=20 if method in table.BASELINES else 17, head_bits=24, range_checks=False,
                prompt_tokens=3 if method in ('pt','zo-pt') else 0, rank=64, sigma=.001,
                matrix_lr=.01, vector_lr=.0001, ns_iterations=5, lr=.001, epsilon=.01,
                lora_rank=4 if method == 'zo-lora' else None)


class EscortTests(unittest.TestCase):
    def test_secret_muon_matches_float_reference(self):
        with TemporaryDirectory() as tmp:
            mp.spawn(compare_muon, args=(Path(tmp, 'store').as_uri(),), nprocs=3, join=True)

    def test_three_party_pt_and_zo(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, q, count in [('pt', 0, 27), ('zo-pt', 8, 39), ('zo-lora', 16, 117)]:
                a = SimpleNamespace(mode='fixture', dataset='fixture', batch_size=4, device='cpu',
                                    output=root/method, chunk=2**21, q=q, method=method, repeat=1)
                launch(a)
                row = json.loads((a.output/'report.json').read_text())
                self.assertEqual(row['trainable_parameters'], count)
                costs = table.check(row, method, q, 1, True)
                self.assertGreater(costs['optimizer']['online_est_bytes'], 0)
                self.assertEqual(costs['backward']['online_est_bytes'] == 0, bool(q))

    def test_means_only_after_three_and_compatible(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for repeat in table.REPEATS:
                for method, q, key in table.variants():
                    path = root/key/str(repeat)/'report.json'
                    path.parent.mkdir(parents=True)
                    row = fake_report(method, q, repeat)
                    path.write_text(json.dumps(row))
                summary = table.collect(root)
                if repeat < 3:
                    self.assertIn('ESCORT (ZO-SFT) | --', summary)
                    self.assertNotIn('SFT | 1.000', summary)
            self.assertEqual(summary.count('| SFT | 2.000 | 0.000002 |'), 2)
            self.assertEqual(summary.count('| ESCORT (ZO-PT) | 2.000 | 0.000002 | 0.000 | 0.000000 |'), 2)
            with self.assertRaisesRegex(ValueError, 'visible_devices'):
                table.collect(root, expected=dict(visible_devices='2,3,4'))
            for q in table.QS:
                tex = (root/f'table-q{q}.tex').read_text()
                self.assertIn(f'$q={q}$', tex)
                self.assertEqual(tex.count('ESCORT ('), 4)
            row['source']['public_indices'][0] = 22
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'source'):
                table.collect(root)
            with self.assertRaisesRegex(ValueError, 'forward_passes'):
                table.check(dict(fake_report('zo-sft', 16, 3), forward_passes=9), 'zo-sft', 16, 3, False)

    def test_queue_and_skip(self):
        busy = [(79000, 0), (79000, 20), (12000, 0)]
        idle = [(79000, 1)]*3
        with patch.object(table, 'idle_snapshot', side_effect=[idle, busy, idle, idle, idle]), \
             patch.object(table.time, 'sleep') as pause:
            table.wait_free([0,1,2])
            self.assertEqual(pause.call_count, 4)
        with TemporaryDirectory() as tmp, patch.object(table, 'launch') as worker:
            root = Path(tmp)
            a = SimpleNamespace(methods=[], repeat=None, q=None, retry=False, wait_free=False)
            table.run(a, root, True)
            self.assertEqual(worker.call_count, 9)
            worker.reset_mock()
            a.methods = ['lp']
            folder = root/'lp'/'1'
            folder.mkdir(parents=True)
            (folder/'report.json').write_text('{"status":"failed"}')
            with self.assertRaises(FileExistsError):
                table.run(a, root, True)
            a.retry = True
            table.run(a, root, True)
            self.assertTrue(list(folder.parent.glob('1.incomplete-*')))
            worker.assert_called_once()
            worker.reset_mock()
            row = fake_report('lp', 0, 1)
            row.update(dataset='fixture', device='cpu')
            folder.mkdir()
            (folder/'report.json').write_text(json.dumps(row))
            table.run(a, root, True)
            worker.assert_not_called()
