"""Tests use the public mini-transformer and never read a real checkpoint."""
import contextlib
import csv
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from training.core import ZOConfig, PlainAdam, basis, direction
from training.model import fixture, forward
from . import grid_fot as panel
from .data import CifarData


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grid_subspace_and_order(self):
        spec = dict(dim=6, grid=[16, 16])
        bank = panel.grid_bank(spec, 19)
        torch.testing.assert_close(bank.T @ bank, torch.eye(64, dtype=torch.float64))
        torch.testing.assert_close(bank, panel.grid_bank(spec, 19))
        self.assertFalse(torch.equal(bank, panel.grid_bank(spec, 20)))
        raw = torch.randn(64, 6, 4, 4, dtype=torch.float64,
                          generator=torch.Generator().manual_seed(120))
        first = F.interpolate(raw[:1], size=(16, 16), mode="bilinear", align_corners=False)
        first = first.flatten(2).transpose(1, 2).reshape(-1)
        torch.testing.assert_close(first, bank[:, 0] * (bank[:, 0] @ first))

    def test_original_fot_equivalence_and_two_calls(self):
        spec, params = fixture()
        ops = AccuracyPlainOps(params)
        cfg = ZOConfig(rank=4)
        opt, legacy = PlainAdam(cfg), PlainAdam(cfg)
        matrix = basis(24, cfg)
        x = torch.randn(4, 3, 4, 4, dtype=torch.float64) * .1
        y = torch.tensor([0, 1, 2, 0])
        for step in range(1, 5):
            with patch.object(panel, "forward", wraps=forward) as predict:
                plus, minus, u = panel.two_queries(spec, ops, matrix, opt, x, y)
                self.assertEqual(predict.call_count, 2)
                self.assertTrue(all(c.args[2] is x for c in predict.call_args_list))
            opt.update(plus - minus, u)
            d = direction(step, cfg)
            p = matrix @ (legacy.z + cfg.sigma * d)
            m = matrix @ (legacy.z - cfg.sigma * d)
            delta = F.cross_entropy(forward(spec, ops, x, p), y).item()
            delta -= F.cross_entropy(forward(spec, ops, x, m), y).item()
            legacy.update(delta, d)
            for attr in ("z", "m", "v"):
                self.assertTrue(torch.equal(getattr(opt, attr), getattr(legacy, attr)))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stub = self.root / "stub"
        stub.write_text("fixture")
        self.args = ["--device", "cpu", "--seeds", "3", "4", "--steps", "7",
                     "--val-samples", "5", "--eval-batch-size", "3", "--batch-size", "2",
                     "--eval-every-steps", "2"]
        for key in ("archive", "splits", "head", "checkpoint", "fixed-student", "mpcvit-root"):
            self.args.extend(["--" + key, str(stub)])
        images = np.random.default_rng(42).integers(0, 256, size=(14, 3, 4, 4), dtype=np.uint8)
        self.archive = {"train": (images, np.arange(len(images)) % 3), "archive_sha256": "fixture"}
        self.data = {f"party-{i}": CifarData(self.archive, "train", range(3*i, 3*i+3), 4)
                     for i in range(3)}
        self.data["val"] = CifarData(self.archive, "train", range(9, 14), 4)

    def exercise(self, folder, *extra):
        root = self.root / folder
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            load = stack.enter_context(patch.object(panel, "load_data", return_value=(self.archive, {}, self.data)))
            stack.enter_context(patch.object(panel, "source_model", side_effect=lambda _: fixture()))
            stack.enter_context(patch.object(panel, "load_head", return_value={"allow_plaintext_gelu_out_of_range": False}))
            stack.enter_context(patch.object(panel, "install_head", side_effect=lambda spec, p, h: (spec, p)))
            stack.enter_context(patch.object(panel, "CifarData", side_effect=lambda a, k, ids: CifarData(a, k, ids, 4)))
            panel.main(self.args + ["--output", str(root), *extra])
            self.assertFalse(load.call_args.kwargs["include_test"])
        return json.loads((root / "report.json").read_text())

    def test_partial_batches_and_replay_across_epochs(self):
        a = panel.arguments(self.args + ["--output", str(self.root)])
        stream = list(itertools.islice(panel.training_stream(self.data, a, 3, 0), 9))
        self.assertEqual([y.numel() for _, _, _, y in stream], [2, 2, 2, 1, 1, 1, 2, 2, 2])
        for offset in (1, 5, 6, 8):
            resumed = next(panel.training_stream(self.data, a, 3, offset))
            torch.testing.assert_close(resumed, stream[offset])

    def test_resume_and_fixed_endpoints(self):
        direct = self.exercise("direct")
        self.assertEqual(len(direct["runs"]), 8)
        self.assertEqual(len(direct["summary"]), 4)
        for run in direct["runs"]:
            self.assertEqual([r["step"] for r in run["observations"]], [2, 4, 6, 7])
            last = run["observations"][-1]
            self.assertEqual((last["queries"], last["training_samples"]), (14, 11))
            val = last["validation"]
            self.assertEqual(val["correct"] - direct["initial_validation"]["correct"],
                             val["wrong_to_correct"] - val["correct_to_wrong"])
        # Interrupt the second arm after a persisted evaluation.
        original = panel.two_queries
        count = 0

        def interrupt(*args):
            nonlocal count
            count += 1
            if count == 13:
                raise KeyboardInterrupt
            return original(*args)

        with patch.object(panel, "two_queries", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("partial")
        with self.assertRaises(FileExistsError):
            self.exercise("partial")
        with self.assertRaisesRegex(ValueError, "identical"):
            self.exercise("partial", "--resume", "--lr", "0.01")
        resumed = self.exercise("partial", "--resume")
        self.assertEqual(resumed["summary"], direct["summary"])
        with (self.root / "partial/metrics.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 32)
        self.assertEqual((self.root / "direct/metrics.csv").read_bytes(),
                         (self.root / "partial/metrics.csv").read_bytes())
        for left, right in zip(direct["runs"], resumed["runs"]):
            for a, b in zip(left["observations"], right["observations"]):
                self.assertEqual(a["range_audit"], b["range_audit"])
                self.assertEqual(a["cumulative"], b["cumulative"])

    def test_summary_pairs_by_seed_and_uses_last_observation(self):
        report = dict(options=dict(seeds=[4, 3]), initial_validation=dict(top1=.60), runs=[])
        for name, values in (("grid-r16", [.65, .61]), ("random-r16", [.61, .63]),
                             ("random-r4", [.60, .61])):
            for seed, score in zip([3, 4], values):
                rows = [dict(validation=dict(top1=.99, loss=.01)),
                        dict(validation=dict(top1=score, loss=.5))]
                report["runs"].append(dict(seed=seed, name=name, status="completed", observations=rows))
        result = panel.summarize(report)[-1]
        self.assertEqual(result["method"], "grid-r16")
        self.assertAlmostEqual(result["mean_top1"], .63)
        self.assertAlmostEqual(result["vs_no_prompt_pp"], 3.)
        self.assertAlmostEqual(result["vs_original_pp"], 2.5)
        self.assertAlmostEqual(result["vs_same_rank_pp"], 1.)
        np.testing.assert_allclose(result["vs_same_rank_paired_pp"], [-2., 4.])

    def test_checkpoint_integrity(self):
        report = self.exercise("interrupted")
        run = report["runs"][-1]
        run["status"] = report["status"] = "running"
        run["observations"].pop()
        root = self.root / "interrupted"
        (root / "report.json").write_text(json.dumps(report))
        (root / run["observations"][-1]["checkpoint"]).write_bytes(b"partial file")
        with self.assertRaisesRegex(ValueError, "checkpoint checksum mismatch"):
            self.exercise("interrupted", "--resume")

    def test_range_failure_excludes_incomplete_pairs(self):
        original = panel.two_queries

        def fail_once(*args):
            opt = args[3]
            if opt.config.rank == 16 and opt.step == 3 and opt.config.seed == 3:
                return 2., 1., direction(4, opt.config)
            return original(*args)

        with patch.object(panel, "two_queries", side_effect=fail_once), self.assertRaises(SystemExit):
            self.exercise("failure")
        report = json.loads((self.root / "failure/report.json").read_text())
        self.assertEqual(report["status"], "range_failure")
        self.assertEqual([row["method"] for row in report["summary"]], ["random-r4", "grid-r4"])
        self.assertEqual(report["runs"][2]["attempted_step"], 4)
        self.assertEqual(report["runs"][-1]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
