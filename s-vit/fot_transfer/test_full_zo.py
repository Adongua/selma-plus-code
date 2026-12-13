"""Tests for two-call full-parameter updates, pairing and restart."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from training.model import fixture, forward
from . import full_zo as zo
from . import full_zo_study as study
from .data import CifarData


class DirectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.spec, self.params = fixture()
        self.x = torch.randn(3, 3, 4, 4, generator=torch.Generator().manual_seed(9),
                             dtype=torch.float64)*.1
        self.y = torch.arange(3)
        self.zero = self.x.new_zeros(4, 6)

    def test_direction_shape_rank_and_replay(self):
        for method in zo.METHODS:
            with self.subTest(method=method):
                sampler = zo.Directions(method, 17, 2, 3)
                rng = torch.get_rng_state()
                for step in range(1, 6):
                    z = sampler.sample(self.params, step)
                    self.assertEqual(set(z), set(self.params))
                    torch.testing.assert_close(z, zo.Directions(method, 17, 2, 3).sample(self.params, step),
                                               rtol=0, atol=0)
                    matrix = z["conv.weight"].flatten(1)
                    rank = int(torch.linalg.matrix_rank(matrix))
                    self.assertEqual(rank, 6 if method == "mezo" else 2)
                    if method == "subspace-mezo":
                        for basis in sampler.bases.values():
                            eye = torch.eye(basis.size(1), dtype=basis.dtype)
                            torch.testing.assert_close(basis.T @ basis, eye)
                    if method != "mezo":
                        if step == 1:
                            first = sampler.bases
                        elif step == 2:
                            self.assertIs(first, sampler.bases)
                        elif step == 3:
                            self.assertFalse(torch.equal(first["conv.weight"], sampler.bases["conv.weight"]))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_two_forwards_symmetry_and_all_tensors_updated(self):
        for method in zo.METHODS:
            sampler = zo.Directions(method, 5, 2, 3)
            ops = AccuracyPlainOps(self.params)
            sigma, lr = .001, 1e-5
            for step in (1, 2, 3, 4):
                before = {name: value.clone() for name, value in ops.params.items()}
                snapshots = []

                def trace(spec, active, images, zero):
                    self.assertIs(images, self.x)
                    self.assertFalse(torch.is_grad_enabled())
                    snapshots.append(active.params)
                    return forward(spec, active, images, zero)

                with patch.object(zo, "forward", side_effect=trace):
                    plus, minus, c = zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, step, sigma, lr)
                self.assertEqual(len(snapshots), 2)
                self.assertEqual(c, (plus-minus)/(2*sigma*(2 if method == "lozo" else 1)))
                self.assertNotEqual(c, 0.)
                for k, value in before.items():
                    a, b = (d[k] for d in snapshots)
                    torch.testing.assert_close((a+b)/2, value, rtol=0, atol=1e-14)
                    direction = (a-b)/(2*sigma)
                    self.assertFalse(torch.equal(value, ops.params[k]), (method, step, k))
                    torch.testing.assert_close(ops.params[k], value-lr*c*direction, rtol=0, atol=1e-14)

    def test_directional_derivative_and_descent_on_linear_logits(self):
        # A differentiable two-logit oracle has an analytic derivative at w=0.
        x = torch.ones(1, 1, dtype=torch.float64)
        for method in zo.METHODS:
            ops = AccuracyPlainOps({"head.weight": x.new_zeros((2, 1))})
            sampler = zo.Directions(method, 7, 1, 3)
            z = sampler.sample(ops.params, 1)["head.weight"].T
            target = torch.tensor([0])
            with patch.object(zo, "forward", side_effect=lambda s, o, x, p: o.params["head.weight"].T):
                _, _, c = zo.update({}, ops, x, target, self.zero, sampler, 1, 1e-4, .01)
            self.assertAlmostEqual(c, float((z[0, 1]-z[0, 0])/2), places=9)
            self.assertLess(F.cross_entropy(ops.params["head.weight"].T, target),
                            F.cross_entropy(torch.zeros_like(z), target))

    def test_exception_on_minus_does_not_leave_perturbation(self):
        ops = AccuracyPlainOps(self.params)
        sampler = zo.Directions("lozo", 17, 2, 3)
        with patch.object(zo, "forward", side_effect=[self.x.new_zeros(3, 3), ArithmeticError("minus")]):
            with self.assertRaisesRegex(ArithmeticError, "minus"):
                zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, 1, .001, .01)
        self.assertIs(ops.params, self.params)


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stub = self.root / "stub"
        stub.write_text("fixture")
        self.args = ["--device", "cpu", "--seeds", "7", "--steps", "7", "--eval-every-steps", "2",
                     "--step-interval", "3", "--batch-size", "2", "--eval-batch-size", "3",
                     "--train-eval-samples", "4", "--val-samples", "5"]
        for key in ("archive", "splits", "head", "checkpoint", "fixed-student", "mpcvit-root"):
            self.args.extend(["--" + key, str(stub)])
        images = np.random.default_rng(8).integers(0, 256, size=(14, 3, 4, 4), dtype=np.uint8)
        self.archive = {"train": (images, np.arange(len(images)) % 3), "archive_sha256": "fixture"}
        self.data = {f"party-{i}": CifarData(self.archive, "train", range(3*i, 3*i+3), 4)
                     for i in range(3)}
        self.data["val"] = CifarData(self.archive, "train", range(9, 14), 4)

    def exercise(self, name, *flags):
        root = self.root / name
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            load = stack.enter_context(patch.object(study, "load_data", return_value=(self.archive, {}, self.data)))
            stack.enter_context(patch.object(study, "source_model", side_effect=lambda _: fixture()))
            stack.enter_context(patch.object(study, "load_head", return_value={"allow_plaintext_gelu_out_of_range": False}))
            stack.enter_context(patch.object(study, "install_head", side_effect=lambda s, p, h: (s, p)))
            study.main(self.args + ["--output", str(root), *flags])
            self.assertFalse(load.call_args.kwargs["include_test"])
        return json.loads((root / "report.json").read_text())

    def test_paired_screen_and_selection(self):
        screen = self.exercise("screen")
        self.assertEqual(len(screen["summary"]), 9)
        for r in screen["runs"]:
            self.assertEqual([row["queries"] for row in r["observations"]], [4, 8, 12, 14])
            row = r["observations"][-1]
            self.assertEqual(row["cumulative"]["samples"], 11)
            self.assertTrue(all(t > 0 for t in row["parameter_delta_l2"].values()))
            val = row["validation"]
            self.assertEqual(val["correct"]-screen["initial_validation"]["correct"],
                             val["wrong_to_correct"]-val["correct_to_wrong"])
            self.assertEqual(val["batch_queries"], 2)
        select = ["--select-from", str(self.root / "screen")]
        with self.assertRaisesRegex(ValueError, "separate confirmation"):
            self.exercise("same", *select)
        confirm = self.exercise("confirm", *select, "--seeds", "8", "9")
        self.assertEqual(len(confirm["summary"]), 3)
        self.assertTrue(all(len(g["deltas_pp"]) == 2 for g in confirm["summary"]))
        for method in zo.METHODS:
            candidates = [g for g in screen["summary"] if g["method"] == method]
            winner = min(candidates, key=lambda g: (-g["top1"], g["loss"], g["lr"]))
            self.assertEqual(confirm["rates"][method], [winner["lr"]])

    def test_interrupted_resume_at_refresh_and_corrupt_checkpoint(self):
        calls = 0

        def interrupt(*args):
            nonlocal calls
            calls += 1
            if calls == 10:  # LOZO: after 2 persisted steps, just before basis refresh.
                raise KeyboardInterrupt()
            return zo.update(*args)

        flags = ["--lrs", "1e-6"]
        direct = self.exercise("direct", *flags)
        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("resume", *flags)
        with self.assertRaisesRegex(ValueError, "identical settings"):
            self.exercise("resume", *flags, "--resume", "--sigma", ".002")
        resumed = self.exercise("resume", *flags, "--resume")
        self.assertEqual(direct["summary"], resumed["summary"])
        for left, right in zip(direct["runs"], resumed["runs"]):
            a, b = left["observations"][-1], right["observations"][-1]
            for field in ("validation", "training_subset", "cumulative", "range_audit", "parameter_delta_l2"):
                self.assertEqual(a[field], b[field])
        last = resumed["runs"][-1]
        last["status"] = "running"
        last["observations"].pop()
        (self.root / "resume" / last["observations"][-1]["checkpoint"]).write_bytes(b"broken")
        study.save_report(self.root / "resume", resumed)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.exercise("resume", *flags, "--resume")

    def test_failed_run_does_not_block_other_methods_or_enter_summary(self):
        def fail_mezo(*args):
            if args[5].method == "mezo":
                raise ArithmeticError("range")
            return zo.update(*args)

        with patch.object(study, "update", side_effect=fail_mezo), self.assertRaises(SystemExit):
            self.exercise("failed", "--lrs", "1e-6")
        report = json.loads((self.root / "failed/report.json").read_text())
        self.assertEqual(report["status"], "range_failure")
        self.assertEqual([g["method"] for g in report["summary"]], ["lozo", "subspace-mezo"])
