"""Offline tests of replay, paired experiments and the two-query budget."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from training.core import ZOConfig, PlainAdam, direction
from training.model import fixture, forward
from . import grid_followup as study, grid_fot as base, grid_updates as zo
from .data import CifarData


def model():
    spec, params = fixture()
    spec.update(grid=[4, 4], patches=16, image_shape=[3, 8, 8])
    params["pos"] = params["pos"][:, :1].expand(1, 17, 6)
    return spec, params


class UpdateTests(unittest.TestCase):
    def test_exact_two_forwards_and_individual_reference(self):
        torch.set_num_threads(1)
        spec, params = model()
        ops = zo.BatchPromptOps(params)
        cfg = ZOConfig(rank=16, seed=91)
        matrix = base.grid_bank(spec, cfg.seed)
        active = slice(16, 32)
        z = torch.linspace(-.03, .03, 64, dtype=torch.float64)
        x = torch.randn(4, 3, 8, 8, dtype=torch.float64) * .1
        y = torch.tensor([0, 1, 2, 0])
        for mode in ("shared", "independent", "orthogonal"):
            with patch.object(zo, "forward", wraps=forward) as predict:
                g, ce, peak = zo.estimate(spec, ops, matrix, z, x, y, cfg, 5, mode, active)
                self.assertEqual(predict.call_count, 2)
                self.assertTrue(all(call.args[2] is x for call in predict.call_args_list))
                self.assertIsNone(ops.offsets)
            u = (direction(5, cfg).expand(4, -1) if mode == "shared"
                 else zo.sample_directions(mode, cfg, 5, 4))
            torch.testing.assert_close(u.norm(dim=1), torch.ones(4, dtype=u.dtype))
            if mode == "orthogonal":
                torch.testing.assert_close(u @ u.T, torch.eye(4, dtype=u.dtype))
            values = []
            for sign in (1, -1):
                logits = []
                for i in range(4):
                    coord = z.clone()
                    coord[active] += sign * cfg.sigma * u[i]
                    logits.append(forward(spec, ops, x[i:i+1], matrix @ coord))
                values.append(F.cross_entropy(torch.cat(logits), y, reduction="none"))
            c = cfg.rank * (values[0]-values[1]) / (2*cfg.sigma)
            torch.testing.assert_close(g, (c[:, None]*u).mean(0), atol=1e-11, rtol=1e-11)
            self.assertAlmostEqual(peak, float(c.mean().abs() if mode == "shared" else c.abs().max()))
            self.assertAlmostEqual(ce, float(torch.stack(values).mean()))

    def test_block_adam_and_schedule(self):
        cfg = ZOConfig(rank=16)
        state = zo.new_state(16, 4)
        controls = [PlainAdam(cfg) for _ in range(4)]
        for step in range(1, 12):
            block = (step-1) % 4
            d = direction(step, cfg)
            delta = .002*step
            controls[block].update(delta, d)
            zo.update(state, cfg, block, cfg.rank*delta/(2*cfg.sigma)*d, cfg.lr, 0)
            for key in ("z", "m", "v"):
                torch.testing.assert_close(state[key], torch.cat([getattr(c, key) for c in controls]))
        self.assertEqual(state["counts"], [3, 3, 3, 2])
        self.assertEqual(zo.learning_rate("fixed-0.003", 5, 10), .003)
        self.assertEqual(zo.learning_rate("cosine-0.03", 1, 10), .03)
        self.assertAlmostEqual(zo.learning_rate("cosine-0.03", 6, 10), .015)
        self.assertGreater(zo.learning_rate("cosine-0.03", 10, 10), 0.)
        decayed = zo.new_state(16, 1)
        decayed["z"].fill_(1.)
        zo.update(decayed, cfg, 0, torch.zeros(16), .01, .1)
        torch.testing.assert_close(decayed["z"], torch.full_like(decayed["z"], .999))

    def test_directions_and_cleanup(self):
        cfg = ZOConfig(rank=16)
        for mode in ("independent", "orthogonal"):
            u = zo.sample_directions(mode, cfg, 7, 1)[0]
            torch.testing.assert_close(u, direction(7, cfg))
        with self.assertRaises(ValueError):
            zo.sample_directions("orthogonal", cfg, 1, 17)
        ops = zo.BatchPromptOps({})
        with patch.object(zo, "forward", side_effect=ArithmeticError), self.assertRaises(ArithmeticError):
            zo.estimate({}, ops, torch.eye(16, dtype=torch.float64), torch.zeros(16, dtype=torch.float64),
                        torch.ones(2), torch.zeros(2), cfg, 1, "independent", slice(0, 16))
        self.assertIsNone(ops.offsets)


class StudyTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.source = self.root / "source"
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        imgs = np.random.default_rng(42).integers(0, 256, size=(14, 3, 8, 8), dtype=np.uint8)
        archive = {"train": (imgs, np.arange(14) % 3), "archive_sha256": "fixture"}
        data = {f"party-{i}": CifarData(archive, "train", range(3*i, 3*i+3), 8) for i in range(3)}
        data["val"] = CifarData(archive, "train", range(9, 14), 8)
        def inputs(*args, **kwargs):
            self.assertIs(kwargs.get("include_test"), False)
            return archive, {}, data
        stack.enter_context(patch.object(base, "load_data", side_effect=inputs))
        stack.enter_context(patch.object(base, "load_head", return_value={"allow_plaintext_gelu_out_of_range": False}))
        stack.enter_context(patch.object(base, "source_model", side_effect=lambda _: model()))
        stack.enter_context(patch.object(base, "install_head", side_effect=lambda spec, p, h: (spec, p)))
        stack.enter_context(patch.object(base, "CifarData", side_effect=lambda a, k, ids: CifarData(a, k, ids, 8)))
        stub = self.root / "stub"
        stub.write_text("fixture")
        args = ["--device", "cpu", "--seeds", "3", "4", "--steps", "7", "--val-samples", "5",
                "--eval-batch-size", "3", "--batch-size", "2", "--eval-every-steps", "3"]
        for key in ("archive", "splits", "head", "checkpoint", "fixed-student", "mpcvit-root"):
            args.extend(["--" + key, str(stub)])
        base.main([*args, "--output", str(self.source)])

    def exercise(self, stage, *args, folder=None):
        out = self.root / (folder or stage)
        study.main([stage, "--panel", str(self.source), "--output", str(out), *args])
        return json.loads((out / "report.json").read_text())

    def test_scale_replay(self):
        with patch.object(zo, "estimate", side_effect=AssertionError("training in replay")):
            report = self.exercise("scale")
        self.assertEqual(len(report["summary"]), 12)
        for arms in report["runs"].values():
            for cases in arms.values():
                self.assertAlmostEqual(cases["early"]["prompt_rms"], cases["early-rms"]["prompt_rms"])
                self.assertAlmostEqual(.25*cases["1.00"]["prompt_rms"], cases["0.25"]["prompt_rms"])
                self.assertEqual(cases["early"]["evaluation_queries"], 0)
        with self.assertRaises(FileExistsError):
            self.exercise("scale")
        self.assertEqual(report["summary"], self.exercise("scale", "--resume")["summary"])

    def test_schedule_controls_and_stages(self):
        report = self.exercise("lr")
        self.assertEqual(len(report["summary"]), 5)
        with (self.root / "lr/curves.csv").open() as stream:
            curve = list(csv.DictReader(stream))
        self.assertEqual(len(curve), 15)
        self.assertEqual([int(row["step"]) for row in curve if row["case"] == "fixed-0.03"], [3, 6, 7])
        for row in curve:
            self.assertEqual(int(row["training_batch_queries"]), 2 * int(row["step"]))
        row = report["runs"]["grid-r16"]["3"]
        self.assertEqual(row["fixed-0.03"]["new_train_queries"], 0)
        for policy in study.POLICIES[1:]:
            self.assertEqual(row[policy]["new_train_queries"], 14)
            self.assertEqual(row[policy]["samples"], 11)
        for stage in ("directions", "blocks", "decay"):
            r = self.exercise(stage, "--policy", "cosine-0.01")
            cases = r["runs"]["grid-r16"]["3"]
            self.assertEqual(cases["cosine-0.01"]["sha256"], row["cosine-0.01"]["sha256"])
            self.assertEqual(cases["cosine-0.01"]["new_train_queries"], 0)
            if stage == "blocks":
                self.assertEqual(cases["cyclic-64"]["block_updates"], [2, 2, 2, 1])

    def test_shared_training_reproduces_existing_control(self):
        args = study.parse(["lr", "--panel", str(self.source), "--output", str(self.root / "redo")])
        panel = study.Panel(self.source)
        run, matrix = panel.basis_for("grid-r16", 3)
        report = {"progress": {}}
        case = zo.Case("repeat", "fixed-0.03")
        last = zo.train_one(panel, 3, matrix, case, args, report, lambda: None)
        expected = run["observations"][-1]
        self.assertAlmostEqual(last["validation"]["loss"], expected["validation"]["loss"], places=12)
        self.assertEqual(last["validation"]["correct"], expected["validation"]["correct"])
        state = torch.load(args.output / last["checkpoint"], map_location="cpu", weights_only=True)["state"]
        torch.testing.assert_close(state["z"], panel.load_z(run, expected), atol=1e-11, rtol=1e-11)

    def test_interruption(self):
        direct = self.exercise("blocks")
        original = zo.estimate
        def interrupt(*args):
            if args[7] == 5:
                raise KeyboardInterrupt
            return original(*args)
        with patch.object(zo, "estimate", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("blocks", folder="partial")
        resumed = self.exercise("blocks", "--resume", folder="partial")
        self.assertEqual(resumed["summary"], direct["summary"])
        for seed in ("3", "4"):
            for x, y in zip(resumed["traces"][seed]["cyclic-64"], direct["traces"][seed]["cyclic-64"]):
                for key in ("mean_perturbed_ce", "validation", "range_audit", "block_updates"):
                    self.assertEqual(x[key], y[key])

    def test_corrupt_snapshot_and_failed_arm(self):
        with patch.object(zo, "estimate", side_effect=ArithmeticError("range")), self.assertRaises(SystemExit):
            self.exercise("directions")
        report = json.loads((self.root / "directions/report.json").read_text())
        self.assertEqual(len(report["summary"]), 1)
        self.assertEqual(len(report["failures"]), 4)
        (self.source / "3/grid-r16/step-000007.pt").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.exercise("scale")


if __name__ == "__main__":
    unittest.main()
