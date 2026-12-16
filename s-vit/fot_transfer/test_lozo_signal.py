"""Numerical and isolation checks for the offline audit."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from fot_image.plaintext_ops import AccuracyPlainOps
from training.model import fixture, forward
from . import full_zo, lozo_signal as audit, lozo_signal_report as stats
from .data import CifarData
from .full_zo_study import checkpoint
from .grid_fot import training_stream
from .lozo_lr import step_lr
from .lozo_sigma_batch import FORMAT, new_run


class SignalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.spec, self.params = fixture()
        self.zero = self.params["cls"].new_zeros(4, 6)
        self.x = torch.randn(3, 3, 4, 4, generator=torch.Generator().manual_seed(9),
                             dtype=torch.float64)*.1
        self.y = torch.arange(3)

    def test_directional_oracle_and_production_update(self):
        sampler = full_zo.Directions("lozo", 7, 4, 100)
        z = sampler.sample(self.params, 1)
        ops = AccuracyPlainOps(self.params)
        _, g = audit.gradient(self.spec, ops, self.x, self.y, self.zero)
        exact = g.dot(audit.flat(z.values())).item()
        data = [(0, self.x, self.y)]
        small, = audit.finite(self.spec, ops, z, data, self.zero, 1e-7)
        self.assertAlmostEqual(small, exact, places=6)
        production, = audit.finite(self.spec, ops, z, data, self.zero, stats.SIGMA)
        self.assertIs(ops.params, self.params)
        _, _, c = full_zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, 1, stats.SIGMA, 1e-6)
        self.assertEqual(production, 4*c)

    def test_pairing_zero_handling_and_energy(self):
        batches = [dict(owner=i//2, grad_norm=1.) for i in range(4)]
        rows = [dict(exact=[1., 1., 1., -1.], train_sigma=[1., -1., 1., 1.],
                     reference=1., z_norm=1.)]
        m = stats.metrics(rows, batches, 1., "train_sigma")
        self.assertEqual(m["batch_pairs"]["nonzero"], 6)
        self.assertEqual(m["within_owner"]["opposite"], 1)
        self.assertEqual(m["across_owners"]["opposite"], 2)
        self.assertEqual(m["independent"]["agreement"], .75)
        self.assertEqual(m["within_owner_energy_fraction"], .5)
        self.assertEqual(m["same_batch"]["agreement"], .5)
        self.assertEqual(m["cosine_same"], 0.)
        self.assertEqual(m["cosine_independent"], .5)
        self.assertEqual(m["mean_alignment"], .125)
        self.assertAlmostEqual(m["relative_l2"], 2**.5)
        rows[0].update(exact=[0.]*4, reference=0.)
        zeros = stats.metrics(rows, batches, 0., "exact")
        self.assertIsNone(zeros["relative_l2"])
        self.assertIsNone(zeros["cosine_independent"])
        self.assertIsNone(zeros["within_owner_energy_fraction"])
        self.assertEqual(zeros["batch_pairs"]["zeros"], 6)
        self.assertIsNone(zeros["batch_pairs"]["disagreement"])

    def test_probe_reuses_direction_and_keeps_center(self):
        before = {k: p.clone() for k, p in self.params.items()}
        ops = AccuracyPlainOps(self.params)
        batches = [(i, self.x, self.y) for i in range(3)]*2
        with patch.object(audit, "forward", wraps=forward) as calls:
            c = audit.measure(self.spec, ops, self.zero, batches, batches, 7, 0, 2, lambda n: None)
        self.assertEqual(calls.call_count, 12+2*6*4)
        self.assertAlmostEqual(c["half_cosine"], 1.)
        for r in c["directions"]:
            self.assertEqual(len(set(r["train_sigma"])), 1)
            self.assertAlmostEqual(r["exact"][0], r["reference"])
        self.assertEqual(c["metrics"]["train_sigma"]["batch_pairs"]["opposite"], 0)
        self.assertIs(self.params, ops.params)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.params.values()))
        torch.testing.assert_close(self.params, before, rtol=0, atol=0)
        with patch.object(audit, "forward", side_effect=ArithmeticError("range")):
            with self.assertRaises(ArithmeticError):
                audit.finite(self.spec, ops, self.params, batches, self.zero, stats.SIGMA)
            self.assertIs(ops.params, self.params)
            with self.assertRaises(ArithmeticError):
                audit.gradient(self.spec, ops, self.x, self.y, self.zero)
            self.assertIs(ops.params, self.params)

    def test_unused_and_disjoint_batches(self):
        class Indices:
            def __init__(self, offset):
                self.offset = offset

            def __len__(self):
                return 32

            def sample(self, i):
                return torch.tensor(self.offset+i), 1

        data = {f"party-{i}": Indices(32*i) for i in range(3)}
        a = SimpleNamespace(batch_size=4, probe_batches=6, reference_batches=6, steps=4, device="cpu")
        stream = training_stream(data, a, 7, 0)
        used = [next(stream)[2] for _ in range(a.steps)]
        probe, ref = audit.sample_batches(data, a, 7)
        all_ids = torch.cat(used + [x for _, x, _ in probe+ref])
        self.assertEqual(len(all_ids), len(all_ids.unique()))
        for rows in (probe, ref[:3], ref[3:]):
            self.assertEqual({owner for owner, _, _ in rows}, {0, 1, 2})
        a.steps = 14
        with self.assertRaisesRegex(ValueError, "unused"):
            audit.sample_batches(data, a, 7)

    def test_study_restart_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            datafile = root/"input"
            datafile.write_bytes(b"inputs")
            src = root/"source"
            opts = dict(steps=4, cosine_steps=12, seeds=[7], methods=["lozo"], batch_size=4, sigma=.001,
                        lozo_rank=4, step_interval=100, eval_every_steps=2, val_samples=5, device="cpu")
            run = new_run(opts, 7, stats.SIGMA, 4)
            run["status"] = "completed"
            hashes = {k: audit.file_sha256(datafile) for k in ("head", "fixed_student", "checkpoint", "splits")}
            hashes["archive"] = "data"
            source = dict(format=FORMAT, options=opts, allow_gelu_out_of_range=False, hashes=hashes,
                          status="completed", runs=[run])
            for step in (2, 4):
                row = dict(step=step, epoch=1, queries=2*step, cumulative=dict(samples=step*4),
                           step_lr=step_lr(run["config"], step), range_audit=AccuracyPlainOps(self.params).range_report(),
                           validation=dict(samples=5, correct=2, top1=.4, loss=1.))
                params = dict(self.params)
                params["head.bias"] = self.params["head.bias"] + torch.tensor([step*.05, 0., 0.])
                checkpoint(src, source, run, row, params)
                run["observations"].append(row)
            (src/"report.json").write_text(json.dumps(source))
            # Keep the four-patch RSA fixture within its calibrated denominator range.
            x = np.random.default_rng(9).integers(113, 127, size=(96, 3, 4, 4), dtype=np.uint8)
            archive = {"train": (x, np.arange(96)%3), "archive_sha256": "data"}
            data = {f"party-{i}": CifarData(archive, "train", range(i*32, (i+1)*32), 4) for i in range(3)}
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            load = stack.enter_context(patch.object(audit, "load_data", return_value=(archive, {}, data)))
            stack.enter_context(patch.object(audit, "source_model", return_value=(self.spec, self.params)))
            stack.enter_context(patch.object(audit, "load_head", return_value={"allow_plaintext_gelu_out_of_range": False}))
            stack.enter_context(patch.object(audit, "install_head", side_effect=lambda s, p, h: (s, p)))
            args = ["--source", str(src), "--output", str(root/"out"), "--device", "cpu", "--steps", "4",
                    "--probe-batches", "6", "--reference-batches", "6", "--directions", "1"]
            for key in ("archive", "checkpoint", "fixed-student", "mpcvit-root", "head", "splits"):
                args += ["--"+key, str(datafile)]
            path = root/"out"/"report.json"
            bad = src/run["observations"][-1]["checkpoint"]
            saved = bad.read_bytes()
            bad.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit.main(args)
            self.assertEqual(len(json.loads(path.read_text())["centers"]), 2)
            bad.write_bytes(saved)
            with patch.object(audit, "measure", wraps=audit.measure) as measure:
                audit.main([*args, "--resume"])
                self.assertEqual(measure.call_count, 1)
            self.assertFalse(load.call_args.kwargs["include_test"])
            report = json.loads(path.read_text())
            self.assertEqual(report["counts"]["total_forwards"], 3*(24+12))
            self.assertEqual(report["counts"]["backwards"], 36)
            self.assertEqual(report["counts"]["updates"], 0)
            self.assertEqual(list(report["summary"]), ["0", "2", "4"])
            self.assertNotEqual(report["centers"][0]["batches"][0]["loss"], report["centers"][1]["batches"][0]["loss"])
            with self.assertRaisesRegex(ValueError, "identical"):
                audit.main([*args, "--resume", "--directions", "3"])
            with self.assertRaises(FileExistsError):
                audit.main(args)
