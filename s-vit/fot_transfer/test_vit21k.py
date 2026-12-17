"""Offline tests for the frozen ImageNet-21K transfer controls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from . import vit21k_probe as probe
from . import vit21k_head_zo as zo
from .full_zo import Directions


class FakeViT:
    def transformer(self, x):
        if torch.is_grad_enabled():
            raise AssertionError("unexpected backbone graph")
        cls = x[:, 0, 0, 0, None].expand(-1, 768)
        return torch.stack([cls, torch.zeros_like(cls)], dim=1), []


class ViT21kTests(unittest.TestCase):
    def test_cls_order_normalization_and_last_batch(self):
        images = np.zeros((3, 3, 32, 32), dtype=np.uint8)
        images[1] = 255
        images[2] = 127
        with contextlib.redirect_stdout(io.StringIO()):
            x, y = probe.extract_cls(FakeViT(), images, np.arange(3), [1, 2, 0], 2, "cpu", "public")
        self.assertEqual(x.shape, (3, 768))
        self.assertEqual(x.dtype, torch.float64)
        self.assertEqual(y.tolist(), [1, 2, 0])
        torch.testing.assert_close(x[:, 0].float(), torch.tensor([1., -1/255, -1.]))
        self.assertEqual(probe.transform(images[0]).shape, (3, 224, 224))

    def test_wrong_weights_fail_before_loading(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ViT-B-16.pt"
            path.write_bytes(b"not the Google checkpoint")
            with self.assertRaisesRegex(ValueError, "ImageNet-21K"):
                probe.load_vit(path, "cpu")

    def test_two_probes_share_one_direction_and_no_grad(self):
        rng = torch.Generator().manual_seed(2)
        x = torch.randn(4, 8, generator=rng, dtype=torch.double)
        y = torch.arange(4)
        params = {"weight": torch.zeros(10, 8, dtype=torch.double),
                  "bias": torch.zeros(10, dtype=torch.double)}
        sampler = Directions("lozo", 1, 4, 2)
        for step in (1, 2, 3):
            z = sampler.sample(params, step)
            def ce(sign):
                return F.cross_entropy(F.linear(x, params["weight"] + sign * 0.001 * z["weight"],
                                                params["bias"] + sign * 0.001 * z["bias"]), y)
            c = (ce(1) - ce(-1)) / 0.008
            expected = {k: v - 1e-4*c*z[k] for k, v in params.items()}
            with patch.object(zo.F, "linear", wraps=F.linear) as forward:
                zo.head_step(params, x, y, sampler, step, 0.001, 1e-4)
                self.assertEqual(forward.call_count, 2)
            for k in params:
                torch.testing.assert_close(params[k], expected[k])

    def test_pipeline_never_uses_private_or_test_or_adam_head_for_zo(self):
        labels = np.arange(40) % 10
        images = np.zeros((40, 3, 32, 32), dtype=np.uint8)
        groups = {"public": list(range(20)), "val": list(range(20, 40))}
        split = dict(indices=groups, classes=list(zo.CIFAR10_CLASSES))
        archive = dict(train=(images, labels), archive_sha256="dummy")
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            path = root / "indices.json"
            path.write_text(json.dumps(split))
            args = ["probe", "--splits", str(path), "--archive", "archive",
                    "--checkpoint", "ckpt", "--device", "cpu", "--output", str(root/"probe")]
            with patch.object(probe, "load_data", return_value=(archive, split, {})) as load, \
                    patch.object(probe, "make_splits", return_value=groups), \
                    patch.object(probe, "load_vit", return_value=FakeViT()), patch("sys.argv", args):
                probe.main()
            load.assert_called_once_with("archive", str(path), include_test=False)
            report = json.loads((root/"probe/report.json").read_text())
            self.assertEqual(report["selected"], min(report["epochs"], key=lambda v: v["loss"]))
            (root/"probe/head.pt").rename(root/"adam.pt")
            cache = torch.load(root/"probe/features.pt", weights_only=True)
            for key in ("public", "val"):
                x, y = cache[key]
                cache[key] = (x.repeat(250, 1), y.repeat(250))
            torch.save(cache, root/"probe/features.pt")
            args = ["lozo", "--probe", str(root/"probe"), "--output", str(root/"zo"),
                    "--seeds", "7", "--steps", "2"]
            with patch("sys.argv", args), patch.object(torch.Tensor, "backward", side_effect=AssertionError):
                zo.main()
            row = json.loads((root/"zo/report.json").read_text())["runs"][0]
            self.assertEqual(row["initial"]["top1"], 0.1)
            self.assertEqual(row["observations"][-1]["head_queries"], 4)
            self.assertTrue((root/"zo/head-7.pt").is_file())


if __name__ == "__main__":
    unittest.main()
