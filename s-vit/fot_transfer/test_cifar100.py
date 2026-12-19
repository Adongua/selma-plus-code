"""Offline checks for fine-label data preparation and integrity checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import cifar100
from .data import balanced_subset, digest


class Cifar100Tests(unittest.TestCase):
    def test_splits_and_reuse(self):
        with TemporaryDirectory() as tmp:
            archive, splits = Path(tmp)/'data', Path(tmp)/'splits.json'
            archive.touch()
            labels = np.repeat(np.arange(100), 500)
            fixture = ({'train': (None, labels)}, [str(i) for i in range(100)])
            with patch.object(cifar100, 'read_train', return_value=fixture), patch('subprocess.run') as get:
                _, split = cifar100.prepare_data(archive, splits)
                groups = split['indices']
                self.assertEqual([len(g) for g in groups.values()], [5000, 5000, 13334, 13333, 13333])
                self.assertEqual(sorted(sum(groups.values(), [])), list(range(50000)))
                for key in ('val', 'public'):
                    np.testing.assert_array_equal(np.bincount(labels[groups[key]]), np.full(100, 50))
                ids = balanced_subset(groups['val'], labels, 100, classes=100)
                self.assertEqual(labels[ids].tolist(), list(range(100)))
                self.assertEqual(cifar100.prepare_data(archive, splits)[1], split)
                splits.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'split mismatch'):
                    cifar100.prepare_data(archive, splits)
                self.assertEqual(splits.read_text(), '{}')
                get.assert_not_called()

    def test_fail_before_deserialization_and_preserve_existing_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.tar.gz'
            path.write_bytes(b'bad')
            with patch('pickle.load') as load, patch('subprocess.run') as get:
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    cifar100.prepare_data(path, Path(tmp)/'split')
                get.assert_not_called()
                load.assert_not_called()
            self.assertEqual(path.read_bytes(), b'bad')

    def test_publish_only_after_verification(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'cifar.tar.gz'
            partial = Path(str(path)+'.part')
            partial.write_bytes(b'ok')
            with patch.object(cifar100, 'SIZE', 2), patch('subprocess.run') as get:
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    cifar100.download(path)
                self.assertFalse(path.exists())
                with patch.object(cifar100, 'SHA256', digest(partial)):
                    cifar100.download(path)
                self.assertEqual(path.read_bytes(), b'ok')
                self.assertFalse(partial.exists())
                get.assert_not_called()
