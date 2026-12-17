"""Offline checks for the public 1K split, signed-in download plumbing and gate folding."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch
import torch.nn.functional as F

from hattention import imagenet_data as data
from hattention.imagenet_search import SearchOps, costs
from hattention.reference import grouped_hattention
from hattention.vit21k import EPS, IMAGENET_FORMAT, StudentOps, layout, shapes


class ImageNetTests(unittest.TestCase):
    def test_subset_download_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        names = ['data/train-00000-of-00002.parquet', 'data/train-00001-of-00002.parquet']
        info = SimpleNamespace(sha='pinned', siblings=[SimpleNamespace(rfilename=n) for n in names])
        calls = []
        def fetch(repo, *, filename, revision, repo_type, cache_dir, token):
            calls.append(filename)
            if len(calls) == 2:
                raise ConnectionError('interrupted')
            path = Path(cache_dir)/'shard.parquet'
            count = 30
            pq.write_table(pa.table({'image': [dict(path=None, bytes=b'image')]*(2*count),
                                     'label': [0]*count+[1]*count}), path)
            return path
        hub = SimpleNamespace(HfApi=lambda: SimpleNamespace(dataset_info=lambda *a, **k: info),
                              get_token=lambda: 'secret', hf_hub_download=fetch)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, huggingface_hub=hub), \
                patch.object(data, 'taxonomy', return_value={'n00000001': 60, 'n00000002': 60}), \
                patch('shutil.disk_usage', return_value=SimpleNamespace(free=20*1024**3)), patch('builtins.print'):
            root = Path(tmp)
            with self.assertRaises(ConnectionError):
                data.download_subset(root)
            data.download_subset(root)
            data.download_subset(root)
            self.assertEqual(calls, [*names, names[1]])
            self.assertEqual([len(list((root/'train'/c).glob('*.JPEG'))) for c in ('n00000001', 'n00000002')], [60, 60])
            self.assertNotIn('secret', (root/'subset-download.json').read_text())

    def test_offline_subset(self):
        counts = {'n00000001': 36, 'n00000002': 60}
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, 'taxonomy', return_value=counts), \
                patch('builtins.print'):
            root = Path(tmp)
            state = dict(repo=data.REPO, revision='pinned', per_class=60, done=['first'])
            data.write_json(root/'subset-download.json', state)
            for c, count in counts.items():
                directory = root/'train'/c
                directory.mkdir(parents=True)
                for i in range(count):
                    Image.new('RGB', (8, 8), (i, 0, 0)).save(directory/f'{i}.JPEG')
            with self.assertRaisesRegex(ValueError, 'n00000001'):
                data.prepare_subset(root, root/'full')
            self.assertFalse((root/'full').exists())
            splits = root/'splits'
            data.prepare_subset(root, splits, 36)
            data.prepare_subset(root, root/'repeat', 36)
            self.assertEqual((splits/'manifest.json').read_bytes(), (root/'repeat/manifest.json').read_bytes())
            self.assertEqual(json.loads((root/'subset-download.json').read_text()), state)
            self.assertEqual(len(list((root/'train').glob('*/*.JPEG'))), 96)
            public, val = [data.read_split(splits, k) for k in ('public', 'val')]
            self.assertTrue(set(public).isdisjoint(val))
            for rows, n in ((public, 30), (val, 6)):
                self.assertEqual([label for _, label in rows], [0]*n + [1]*n)
            with self.assertRaises(FileExistsError):
                data.prepare_subset(root, splits, 36)
            damaged = root/'train'/public[0][0]
            damaged.write_bytes(b'incomplete')
            with self.assertRaisesRegex(ValueError, 'got 35'):
                data.prepare_subset(root, root/'short', 36)
            self.assertFalse((root/'short').exists())
            for i in range(36, 60):
                Image.new('RGB', (8, 8)).save(damaged.parent/f'{i}.JPEG')
            data.prepare_subset(root, root/'spares', 36)
            for k in ('public', 'val'):
                self.assertNotIn(public[0], data.read_split(root/'spares', k))
            Image.new('RGB', (8, 8)).save(damaged)
            data.prepare_subset(root, root/'full')
            self.assertEqual([len(data.read_split(root/'full', k)) for k in ('public', 'val')], [100, 20])

    def test_official_counts(self):
        counts = data.taxonomy()
        self.assertEqual((len(counts), sum(counts.values())), (1000, 1281167))
        self.assertEqual(next(iter(counts)), 'n01440764')
        matrix = data.partition(counts.values(), data.SIZES)
        self.assertEqual([sum(c) for c in zip(*matrix.values())], list(counts.values()))
        self.assertEqual([sum(c) for c in matrix.values()], [230610, 128117, 307480, 307480, 307480])
        self.assertGreater(min(matrix['public']), 0)
        self.assertGreater(min(matrix['val']), 0)

    def test_splits_and_loader(self):
        counts = dict(n00000001=10, n00000002=10)
        sizes = dict(public=6, val=2, party0=4, party1=4, party2=4)
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, 'taxonomy', return_value=counts), \
                patch.object(data, 'SIZES', sizes), patch('builtins.print'):
            root = Path(tmp)
            for wnid in counts:
                directory = root/'train'/wnid
                directory.mkdir(parents=True)
                for i in range(10):
                    Image.new('RGB', (31, 29), 'red').save(directory/f'{i}.png')
            splits = root/'split'
            data.prepare(root, splits)
            data.prepare(root, root/'other')
            self.assertEqual((splits/'manifest.json').read_bytes(), (root/'other/manifest.json').read_bytes())
            all_rows = [p for k in sizes for p in (splits/(k+'.txt')).read_text().splitlines()]
            self.assertEqual((len(set(all_rows)), len(all_rows)), (20, 20))
            rows = data.read_split(splits, 'public')
            self.assertEqual(sorted(y for _, y in data.subset(rows, 2)), [0, 1])
            self.assertEqual(data.subset(rows, 2), data.subset(rows, 6)[:2])
            x, y, i = data.Images(root, rows)[0]
            self.assertEqual(tuple(x.shape), (3, 224, 224))
            self.assertEqual(x[:, 0, 0].tolist(), [1, -1, -1])
            self.assertEqual((y, i), (0, 0))
            with self.assertRaises(ValueError):
                data.read_split(splits, 'party0')
            (splits/'val.txt').write_text('tampered')
            with self.assertRaises(ValueError):
                data.read_split(splits, 'val')
            with self.assertRaises(FileExistsError):
                data.prepare(root, splits)

    def test_download_interrupted_then_resume(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('requires pyarrow')
        names = ['data/train-00000-of-00002.parquet', 'data/train-00001-of-00002.parquet']
        info = SimpleNamespace(sha='pinned', siblings=[SimpleNamespace(rfilename=n)
                               for n in names + ['data/validation-00000-of-00001.parquet']])
        api = Mock()
        api.dataset_info.return_value = info
        buf = io.BytesIO()
        Image.new('RGB', (4, 4)).save(buf, 'JPEG')
        calls = []

        def get(repo, *, filename, revision, repo_type, cache_dir, token):
            calls.append(filename)
            self.assertEqual((repo, revision, repo_type, token), (data.REPO, 'pinned', 'dataset', 'example-token'))
            if len(calls) == 2:
                raise ConnectionError()
            file = Path(cache_dir)/'shard.parquet'
            record = dict(path='n00000001_x.jpg', bytes=buf.getvalue())
            pq.write_table(pa.table(dict(image=[record], label=[0])), file)
            return file

        hub = SimpleNamespace(HfApi=lambda: api, get_token=lambda: 'example-token', hf_hub_download=get)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, huggingface_hub=hub), \
                patch.object(data, 'taxonomy', return_value={'n00000001': 2}), \
                patch.object(data, 'SIZES', {'public': 2}), patch('builtins.print'):
            root = Path(tmp)
            with self.assertRaises(ConnectionError):
                data.download(root)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                data.prepare(root, root/'split')
            data.download(root)
            data.download(root)
            api.dataset_info.assert_called_once()
            self.assertEqual(calls, [*names, names[1]])
            state = (root/'download.json').read_text()
            self.assertNotIn('example-token', state)
            self.assertEqual(json.loads(state)['done'], dict.fromkeys(names, 1))
            data.prepare(root, root/'split')
            self.assertEqual(len(data.read_split(root/'split', 'public')), 2)
            row = dict(path='n00000002_x.jpg', bytes=buf.getvalue())
            pq.write_table(pa.table(dict(image=[row], label=[0])), root/'bad.parquet')
            with self.assertRaisesRegex(ValueError, 'label order'):
                data.parquet_images(root/'bad.parquet', root/'train', ['n00000001'], 'bad')

    def test_1000_class_student_and_budget(self):
        self.assertEqual(shapes(1000)['head.weight'], (1000, 768))
        self.assertEqual(shapes()['head.weight'], (10, 768))
        with self.assertRaises(ValueError):
            costs(None, 2, 48)
        with patch('hattention.imagenet_search.load_complete_tables', return_value=({}, {})):
            with self.assertRaisesRegex(ValueError, 'wide Q17'):
                costs('incompatible', 2, 48)

    def test_calibration_margin(self):
        # At this small denominator Q17 has little precision in individual weights.
        x = torch.ones(1, 1, 100, 1, dtype=torch.float64)
        ops = StudentOps({}, audit=True)
        ops.check(x, 16, 'b0.q')
        ops.attention(.52*x, -x, x, {'paths': ['rsa']}, {'grid': (1, 99), 'source': IMAGENET_FORMAT})
        self.assertIn('b0.rsa.denominator', ops.report()['failures'])

    def test_export_preserves_both_fitted_endpoints(self):
        torch.manual_seed(1)
        params = {'cls': torch.zeros(1)}
        spec = layout([['rsa']*4 + ['lsa']*8 for _ in range(12)], 1000)
        self.assertEqual(spec['source'], IMAGENET_FORMAT)
        fits = []
        for i in range(12):
            params[f'b{i}.proj.weight'] = torch.randn(6, 24)
            params[f'b{i}.proj.bias'] = torch.randn(6)
            lsa, mixer = [(torch.randn(12), torch.randn(12, 2)) for _ in range(2)]
            for a, b in zip(lsa, mixer):
                b[:4] = a[:4]
            fits.append((lsa, mixer))
        ops = SearchOps(params, spec, fits, costs(None, None, 48))
        q, k, v = torch.randn(3, 1, 12, 197, 2)*.2
        ops.gates[0](q, k, v).square().mean().backward()
        self.assertGreater(abs(ops.gates[0].lsa_alpha.grad), 0)

        def project(i, t):
            return F.linear(t.transpose(1, 2).reshape(1, 197, 24),
                            params[f'b{i}.proj.weight'], params[f'b{i}.proj.bias'])

        with torch.no_grad():
            before = []
            for i, g in enumerate(ops.gates):
                g.lsa_alpha.fill_(int(i < 6))
                before.append(project(i, g(q, k, v)))
            fixed, selection = ops.export()
            self.assertEqual(selection['costs']['lsa_heads'], 48)
            for i, block in enumerate(fixed['blocks']):
                self.assertEqual(block['paths'][:4], ['rsa']*4)
                self.assertEqual(block['paths'][4:], ['lsa' if i < 6 else 'mixer']*8)
                raw = grouped_hattention(q, k, v, block['paths'], rho=2**-.5,
                                         epsilon=EPS, patch_grid=(14, 14))
                torch.testing.assert_close(project(i, raw), before[i], atol=2e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
