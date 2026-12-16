"""Isolation, cost, sign and replay checks for history-guided LOZO probes."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fot_image.plaintext_ops import AccuracyPlainOps
from training.model import fixture, forward
from . import full_zo as zo, lozo_guidance as audit, lozo_guidance_report as stats
from . import lozo_momentum_report, lozo_sigma_batch
from .data import CifarData
from .full_zo_study import checkpoint
from .grid_fot import training_stream
from .lozo_lr import step_lr
from .lozo_momentum import LowRankMomentum


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.spec, self.params = fixture()
        self.zero = self.params["cls"].new_zeros(4, 6)

    def test_lifted_norm_and_mixture(self):
        sampler = zo.Directions("lozo", 1, 4, 100)
        random = sampler.sample(self.params, 1251)
        history = sampler.sample(self.params, 1250)
        length, arms = audit.matched(random, history, .5)
        self.assertIs(random, arms["random"])
        for direction in arms.values():
            self.assertAlmostEqual(audit.norm(direction), length)
        for alpha, expected in ((0., "random"), (1., "history")):
            _, endpoint = audit.matched(random, history, alpha)
            torch.testing.assert_close(endpoint["mixed"], arms[expected])
        with self.assertRaisesRegex(ArithmeticError, "zero"):
            audit.matched(random, {k: p*0 for k, p in history.items()}, .5)

    def test_sign_selection_uses_only_probe_and_model_restored(self):
        # For logits (w,0), label 1 wants w to decrease. B has the opposite label.
        params = {"w": torch.zeros(1, dtype=torch.float64)}
        ops = AccuracyPlainOps(params)
        a = (1, torch.ones(1), torch.tensor([1]))
        b = (2, torch.zeros(1), torch.tensor([0]))
        z = {"w": torch.ones_like(params["w"])}
        seen = []

        def logits(spec, active, x, zero):
            self.assertFalse(torch.is_grad_enabled())
            seen.append(x.item())
            return torch.stack((active.params["w"], params["w"]), dim=1)

        def trial(probe, check):
            return audit.compare({}, ops, self.zero, probe, check, z, {"w": -z["w"]},
                                 dict(sigma=.002, rank=4), 1e-6)
        with patch.object(audit, "forward", side_effect=logits):
            result = trial(a, b)
            self.assertEqual(seen, [0]+[1, 1, 0, 0, 0]*3)
            aligned = trial(a, a)
            for name, row in result["arms"].items():
                self.assertEqual(row["c"], aligned["arms"][name]["c"])
                self.assertAlmostEqual(abs(row["c"]), .125)
                self.assertLess(row["signed_gain"], 0)
                self.assertLess(row["lozo_gain"], 0)
                self.assertGreater(aligned["arms"][name]["lozo_gain"], 0)
            self.assertGreater(result["arms"]["history"]["prior_gain"], 0)
            self.assertLess(result["arms"]["random"]["prior_gain"], 0)
        self.assertIs(ops.params, params)
        with patch.object(audit, "forward", side_effect=[torch.zeros(1, 2)]*4+[ArithmeticError("range")]):
            with self.assertRaisesRegex(ArithmeticError, "range"):
                trial(a, b)
        self.assertIs(ops.params, params)
        self.assertEqual(ops.params["w"].item(), 0.)

    def test_disjoint_pairs_and_counts(self):
        class Data:
            def __init__(self, offset):
                self.offset = offset

            def __len__(self):
                return 160

            def sample(self, i):
                return torch.tensor(i+self.offset), 0

        data = {f"party-{i}": Data(160*i) for i in range(3)}
        stream = training_stream(data, SimpleNamespace(batch_size=4), 7, 0)
        used = [next(stream)[2] for _ in range(30)]
        pairs = list(audit.paired_batches(stream, 45, "cpu"))
        ids = torch.cat(used+[x for pair in pairs for _, x, _ in pair])
        self.assertEqual(len(ids), len(ids.unique()))
        owners = [(p[0], q[0]) for p, q in pairs]
        self.assertEqual(len(set(owners)), 9)
        self.assertEqual({owners.count(o) for o in owners}, {5})
        self.assertEqual(stats.counts(dict(pairs=45, replay_steps=50), 9)["total_forwards"], 7380)

    def test_paired_summary(self):
        def pair(value):
            return {"arms": {name: dict.fromkeys((*stats.GAINS, "step_l2"), v)
                             for name, v in zip(stats.ARMS, (0., value, -value))}}
        opts = dict(seeds=[7, 8], anchors=[100], replay_steps=50, pairs=2)
        report = dict(options=opts, centers=[dict(seed=7, anchor=100, pairs=[pair(4.), pair(-1.)])])
        with self.assertRaisesRegex(ValueError, "paired"):
            stats.summary(report)
        report["centers"].append(dict(seed=8, anchor=100, pairs=[pair(3.), pair(0.)]))
        summary = stats.summary(report)
        history = summary["overall"]["history"]["lozo_gain"]
        self.assertEqual(history["success"], .5)
        self.assertEqual(history["wins"], .5)
        self.assertEqual(history["paired"], 1.5)
        self.assertEqual(summary["by_step"]["150"]["mixed"]["signed_gain"]["paired"], -1.5)

    def test_snapshot_replay_pairing_restart_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            stub = root/"input"
            stub.write_text("fixture")
            src = root/"source"
            opts = dict(steps=300, cosine_steps=10002, seeds=[7], methods=["lozo"], batch_size=4,
                        sigma=.002, lozo_rank=4, step_interval=100, eval_every_steps=100, device="cpu")
            run = lozo_sigma_batch.new_run(opts, 7, .002, 4)
            run.update(case="momentum", status="completed")
            cfg = run["config"]
            cfg.update(optimizer="momentum", beta=.9, reset_on_refresh=True)
            hashes = {k: audit.file_sha256(stub) for k in ("head", "fixed_student", "checkpoint", "splits")}
            hashes["archive"] = "data"
            source = dict(format=lozo_momentum_report.FORMAT, options=opts, allow_gelu_out_of_range=False,
                          hashes=hashes, status="completed", runs=[run])
            x = np.random.default_rng(9).integers(113, 127, size=(1500, 3, 4, 4), dtype=np.uint8)
            archive = {"train": (x, np.arange(1500)%3), "archive_sha256": "data"}
            data = {f"party-{i}": CifarData(archive, "train", range(i*500, (i+1)*500), 4) for i in range(3)}
            state = LowRankMomentum("momentum", .9)
            sampler = zo.Directions("lozo", 7, 4, 100)
            ops = AccuracyPlainOps(self.params)
            stream = training_stream(data, SimpleNamespace(batch_size=4), 7, 0)
            snapshots = {}
            for step in range(1, 301):
                _, _, x, y = next(stream)
                lr = step_lr(cfg, step)
                zo.update(self.spec, ops, x, y, self.zero, sampler, step, .002, lr, momentum=state)
                if step in (150, 250):
                    snapshots[step] = ops.params
                if step % 100 == 0:
                    row = dict(step=step, epoch=1, queries=2*step, cumulative=dict(samples=step*4),
                               step_lr=lr, range_audit=ops.range_report())
                    checkpoint(src, source, run, row, ops.params, state)
                    run["observations"].append(row)
            (src/"report.json").write_text(json.dumps(source))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            load = stack.enter_context(patch.object(audit, "load_data", return_value=(archive, {}, data)))
            stack.enter_context(patch.object(audit, "source_model", return_value=(self.spec, self.params)))
            stack.enter_context(patch.object(audit, "load_head", return_value={"allow_plaintext_gelu_out_of_range": False}))
            stack.enter_context(patch.object(audit, "install_head", side_effect=lambda s, p, h: (s, p)))
            args = ["--source", str(src), "--device", "cpu", "--steps", "300", "--pairs", "9"]
            for key in ("archive", "checkpoint", "fixed-student", "mpcvit-root", "head", "splits"):
                args += ["--"+key, str(stub)]

            def launch(name, *other):
                audit.main([*args, "--output", str(root/name), *other])
                return json.loads((root/name/"report.json").read_text())

            with self.assertRaisesRegex(ValueError, "window"):
                launch("bad", "--pairs", "54")
            bad = src/run["observations"][1]["checkpoint"]
            saved = bad.read_bytes()
            bad.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                launch("paused")
            bad.write_bytes(saved)
            with self.assertRaisesRegex(ValueError, "settings"):
                launch("paused", "--resume", "--pairs", "18")
            with patch.object(audit, "replay", wraps=audit.replay) as replays:
                resumed = launch("paused", "--resume")
                self.assertEqual(replays.call_count, 1)
            with patch.object(audit, "forward", wraps=forward) as trials, patch.object(
                    zo, "forward", wraps=forward) as training:
                report = launch("out")
            self.assertEqual(report, resumed)
            self.assertFalse(load.call_args.kwargs["include_test"])
            self.assertEqual(training.call_count, 200)
            self.assertEqual(trials.call_count, 2*9*16)
            self.assertEqual(report["counts"]["total_forwards"], training.call_count+trials.call_count)
            for row in run["observations"][:-1]:
                a = audit.arguments([*args, "--output", str(root/"out")])
                restored, sampler, history = audit.replay(self.spec, self.params, data, self.zero, a,
                                                          source, run, row)
                torch.testing.assert_close(restored.params, snapshots[row["step"]+50], rtol=0, atol=0)
                self.assertEqual(sampler.refresh, row["step"])
                self.assertGreater(audit.norm(history), 0)
            with patch.object(audit, "compare", side_effect=ArithmeticError("invalid")):
                with self.assertRaisesRegex(ArithmeticError, "invalid"):
                    launch("failed")
            failed = json.loads((root/"failed/report.json").read_text())
            self.assertEqual(failed["status"], "range_failure")
            self.assertNotIn("summary", failed)
