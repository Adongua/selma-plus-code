"""Tests for two-call full-parameter updates, pairing and restart."""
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
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from training.model import fixture, forward
from . import full_zo as zo
from . import full_zo_study as study
from . import lozo_guidance
from . import lozo_followup, lozo_lr, lozo_scope, lozo_scope_probe, lozo_sigma_batch, lozo_sweep
from .data import CifarData
from .lozo_momentum import LowRankMomentum, factor_shape


def nine_blocks():
    from training.model import fixture as mini
    spec, params = mini()
    # Retain the original RSA path once. Repeating its toy weights nine times
    # violates the denominator bound on this four-patch fixture.
    spec["blocks"] += [dict(spec["blocks"][0], paths=["lsa", "lsa", "mixer"]) for _ in range(8)]
    template = {k: v for k, v in params.items() if k.startswith("b0.")}
    for i in range(1, 9):
        params.update({k.replace("b0.", f"b{i}."): v.clone() for k, v in template.items()})
    return spec, params


class DirectionTests(unittest.TestCase):
    def test_signal_probe_never_updates(self):
        spec, params = nine_blocks()
        before = {k: p.clone() for k, p in params.items()}
        ops = AccuracyPlainOps(params)
        z = zo.Directions("lozo", 7, 4, 100).sample(params, 1)
        with patch.object(lozo_scope_probe, "forward", wraps=forward) as calls:
            delta = lozo_scope_probe.measure(spec, params, ops, z, self.x, self.y, self.zero, .002)
        self.assertEqual(calls.call_count, 12)
        self.assertEqual(set(delta)-{"all"}, {lozo_scope_probe.part(k) for k in params})
        self.assertIs(ops.params, params)
        torch.testing.assert_close(before, params, rtol=0, atol=0)
        report = lozo_scope_probe.summarize([dict(delta=dict(zip(lozo_scope_probe.PARTS, [3, 2, 1, 0, -1, 1])))])
        self.assertEqual(report["relative_residual"], 0)
        self.assertEqual(report["parts"]["last3"]["opposite"], 1)
        self.assertEqual(report["parts"]["middle3"]["ties"], 1)

    def test_cached_pair_equals_two_uncached_forwards(self):
        spec, params = nine_blocks()
        sampler = zo.Directions("lozo", 7, 4, 100)
        sigma, lr = .002, 1e-6
        for case in lozo_scope.CASES[1:]:
            for phase in lozo_scope.phases(case, 9, params):
                start = phase["start"]
                with self.subTest(case=case, start=start):
                    ops = AccuracyPlainOps(params)
                    trace = []
                    ops.trace = SimpleNamespace(block_start=trace.append, block_end=lambda _: None)
                    with patch.object(zo, "classify", wraps=zo.classify) as scores:
                        plus, minus, c = zo.update(spec, ops, self.x, self.y, self.zero,
                                                  sampler, 100, sigma, lr, phase=phase)
                    self.assertEqual(scores.call_count, 2)
                    self.assertEqual(trace, list(range(1, 10)) + list(range(start+1, 10)))
                    self.assertEqual(len(trace), phase["block_calls"])
                    z = zo.Directions("lozo", 7, 4, 100).sample(params, 100)
                    for sign, ce in ((1, plus), (-1, minus)):
                        changed = {k: torch.add(params[k], z[k], alpha=sign*sigma) for k in phase["keys"]}
                        expected = forward(spec, AccuracyPlainOps({**params, **changed}), self.x, self.zero)
                        self.assertEqual(F.cross_entropy(expected, self.y).item(), ce)
                    self.assertEqual(c, (plus-minus)/(2*sigma*4))
                    for k, p in params.items():
                        if k in phase["keys"]:
                            self.assertTrue(torch.equal(ops.params[k], torch.add(p, z[k], alpha=-lr*c)))
                        else:
                            self.assertIs(ops.params[k], p)
        with self.assertRaisesRegex(ValueError, "uncached"):
            zo.update(spec, ops, self.x, self.y, self.zero, sampler, 101, sigma, lr,
                      phase=dict(start=8, keys=["b7.qkv.weight"]))

    def test_scope_masks(self):
        _, params = nine_blocks()
        def keys(case):
            return [set(p["keys"]) for p in lozo_scope.phases(case, 9, params)]

        self.assertEqual(keys("head")[0], {"head.weight", "head.bias"})
        self.assertEqual(set.union(*keys("cycle3")), keys("last3")[0])
        self.assertEqual(len(keys("middle3")[0]), len(keys("last3")[0]))
        self.assertEqual(keys("last3")[0] & keys("middle3")[0],
                         {"norm.weight", "norm.bias", "head.weight", "head.bias"})
        self.assertIn("b6.pre.weight", keys("affine3")[0])
        self.assertIn("b8.fc1.bias", keys("affine3")[0])
        self.assertNotIn("b7.qkv.weight", keys("affine3")[0])
        self.assertFalse(any(k.startswith("b7.") for k in keys("last1")[0]))

    def test_sigma_batch_budgets_and_ties(self):
        options = dict(steps=4800, batch_size=4)
        self.assertEqual([lozo_sigma_batch.matched_step(options, b) for b in lozo_sigma_batch.BATCHES],
                         [4800, 2400, 1200, 600, 300])
        groups = [dict(sigma=s, final=dict(summed_correct=count, loss=loss))
                  for s, count, loss in [(0.0005, 8, .2), (.002, 9, .3), (.001, 9, .3)]]
        self.assertEqual(lozo_sigma_batch.select(groups, "final", "sigma"), .001)
        groups[1]["final"]["loss"] = .25
        self.assertEqual(lozo_sigma_batch.select(groups, "final", "sigma"), .002)

    def test_sweep_interval_boundaries_and_tie_breaks(self):
        for interval in lozo_sweep.INTERVALS:
            sampler = zo.Directions("lozo", 7, 4, interval)
            for step, refresh in ((1, 1), (interval-1, 1), (interval, interval),
                                  (interval+1, interval), (2*interval, 2*interval)):
                sampler.sample(self.params, step)
                self.assertEqual(sampler.refresh, refresh)

        def group(correct, ce, rank, interval):
            return dict(final=dict(summed_correct=correct, loss=ce), rank=rank, interval=interval)

        groups = [group(11, .7, 1, 100), group(12, .9, 1, 100),
                  group(12, .8, 4, 100), group(12, .8, 2, 100)]
        self.assertEqual(lozo_sweep.winner(groups)["rank"], 2)
        self.assertEqual(lozo_sweep.winner([groups[-1], group(12, .8, 2, 500)])["interval"], 500)

    def test_cosine_at_production_boundaries(self):
        cfg = dict(lr=1e-6, steps=10002, schedule="cosine", decay_after=0)
        self.assertEqual(lozo_lr.step_lr(cfg, 1), 1e-6)
        self.assertAlmostEqual(lozo_lr.step_lr(cfg, 5002), 5e-7, places=18)
        cfg.update(schedule="delayed-cosine", decay_after=4800)
        self.assertEqual(lozo_lr.step_lr(cfg, 4800), 1e-6)
        self.assertLess(lozo_lr.step_lr(cfg, 4801), 1e-6)
        self.assertGreater(lozo_lr.step_lr(cfg, 10002), 0.)
        self.assertEqual(lozo_lr.step_lr(cfg, 10003), 0.)
        self.assertEqual(lozo_lr.step_lr({"lr": 3e-7}, 10002), 3e-7)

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

    def test_low_rank_momentum_matches_dense_window_and_probe_center(self):
        sigma, beta = .002, .9
        for case in ("momentum", "nesterov"):
            ops = AccuracyPlainOps(self.params)
            sampler = zo.Directions("lozo", 5, 2, 3)
            state = LowRankMomentum(case, beta)
            for step in range(1, 8):
                lr = 1e-4/step
                before = ops.params
                if step in (1, 3, 6):
                    dense = {k: torch.zeros_like(p) for k, p in before.items()}
                directions = zo.Directions("lozo", 5, 2, 3).sample(before, step)
                snapshots = []

                def trace(spec, active, images, zero):
                    self.assertIs(images, self.x)
                    self.assertFalse(torch.is_grad_enabled())
                    snapshots.append(active.params)
                    return forward(spec, active, images, zero)

                with patch.object(zo, "forward", side_effect=trace):
                    a, b, c = zo.update(self.spec, ops, self.x, self.y, self.zero,
                                        sampler, step, sigma, lr, momentum=state)
                self.assertEqual(len(snapshots), 2)
                self.assertEqual(c, (a-b)/(2*sigma*2))
                for key, p in before.items():
                    center = p if case == "momentum" else p-lr*beta*dense[key]
                    for snapshot, sign in zip(snapshots, (1, -1)):
                        torch.testing.assert_close(snapshot[key], center+sign*sigma*directions[key],
                                                   rtol=0, atol=1e-14)
                    dense[key] = beta*dense[key]+(1-beta)*c*directions[key]
                    torch.testing.assert_close(ops.params[key], p-lr*dense[key], rtol=0, atol=1e-14)
                    self.assertEqual(state.buffers[key].shape, factor_shape(p, 2))
                length = torch.cat([(ops.params[k]-p).flatten() for k, p in before.items()]).norm()
                self.assertAlmostEqual(state.update_l2, length.item(), places=14)
                raw = torch.cat([z.flatten() for z in directions.values()]).norm()
                self.assertAlmostEqual(state.raw_update_l2, raw.item()*abs(lr*c), places=14)

    def test_guided_probes_match_frozen_audit_and_dense_history(self):
        ops = AccuracyPlainOps(self.params)
        sampler = zo.Directions("lozo", 17, 4, 3)
        state = LowRankMomentum("guided", .9, alpha=.5)
        lr, sigma = 1e-6, .002
        for step in range(1, 9):
            before = ops.params
            z = zo.Directions("lozo", 17, 4, 3).sample(before, step)
            if step in (1, 3, 6):
                history = {k: torch.zeros_like(p) for k, p in before.items()}
                direction = z
            else:
                _, arms = lozo_guidance.matched(z, history, .5)
                direction = arms["mixed"]
            probes = []

            def trace(spec, active, images, zero):
                self.assertIs(images, self.x)
                self.assertFalse(torch.is_grad_enabled())
                probes.append(active.params)
                return forward(spec, active, images, zero)

            with patch.object(zo, "forward", side_effect=trace):
                plus, minus, c = zo.update(self.spec, ops, self.x, self.y, self.zero, sampler,
                                           step, sigma, lr, momentum=state)
            self.assertEqual(len(probes), 2)
            self.assertEqual(c, (plus-minus)/(2*sigma*4))
            self.assertEqual(state.used_history, step not in (1, 3, 6))
            for k, p in before.items():
                for probe, sign in zip(probes, (1, -1)):
                    torch.testing.assert_close(probe[k], p+sign*sigma*direction[k], atol=1e-14, rtol=0)
                torch.testing.assert_close(ops.params[k], p-lr*c*direction[k], atol=1e-14, rtol=0)
                history[k] = .9*history[k] + .1*c*direction[k]
                m = state.buffers[k]
                self.assertEqual(m.shape, factor_shape(p, 4))
                lifted = (m @ sampler.bases[k].T).reshape_as(p) if p.ndim >= 2 else m
                torch.testing.assert_close(lifted, history[k], atol=1e-12, rtol=1e-12)

    def test_guided_zero_alpha_zero_history_and_failed_probe(self):
        for alpha in (-1., 1., float("nan"), None):
            with self.assertRaises(ValueError):
                LowRankMomentum("guided", .9, alpha=alpha)
        ops = AccuracyPlainOps(self.params)
        ref = AccuracyPlainOps(self.params)
        sampler = zo.Directions("lozo", 7, 4, 100)
        state = LowRankMomentum("guided", .9, alpha=0.)
        for step in (1, 2, 3):
            args = (self.x, self.y, self.zero, sampler, step, .002, 1e-6)
            self.assertEqual(zo.update(self.spec, ops, *args, momentum=state),
                             zo.update(self.spec, ref, *args))
            torch.testing.assert_close(ops.params, ref.params, atol=0, rtol=0)
        state = LowRankMomentum("guided", .9, alpha=.5)
        with patch.object(zo, "forward", return_value=self.x.new_zeros(3, 3)):
            for step in (1, 2):
                zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, step, .002, 1e-6, momentum=state)
                self.assertFalse(state.used_history)
        zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, 3, .002, 1e-6, momentum=state)
        before = ops.params
        saved = state.buffers
        with patch.object(zo, "forward", side_effect=[self.x.new_zeros(3, 3), ArithmeticError("minus")]):
            with self.assertRaisesRegex(ArithmeticError, "minus"):
                zo.update(self.spec, ops, self.x, self.y, self.zero, sampler, 4, .002, 1e-6, momentum=state)
        self.assertIs(ops.params, before)
        self.assertIs(state.buffers, saved)
        self.assertEqual(state.step, 3)

    def test_momentum_restore_across_production_refresh_and_failed_probe(self):
        # A cheap linear classifier exercises actual step 99 -> 100 -> 101.
        params = {"w": self.x.new_zeros(3, 7), "b": self.x.new_zeros(3)}
        ops = AccuracyPlainOps(params)
        sampler = zo.Directions("lozo", 17, 4, 100)
        state = LowRankMomentum("nesterov", .9)
        def train(ops, sampler, state, step):
            return zo.update({}, ops, self.x, self.y[:1], self.zero, sampler, step, .002,
                             1e-4, momentum=state)
        def logits(spec, ops, x, zero):
            return (ops.params["w"].sum(1) + ops.params["b"])[None]

        with patch.object(zo, "forward", side_effect=logits):
            for step in range(1, 102):
                if step in (99, 100, 101):
                    replay = LowRankMomentum("nesterov", .9)
                    fresh = zo.Directions("lozo", 17, 4, 100)
                    replay.restore(state.state_dict(), ops.params, fresh, step-1)
                    other = AccuracyPlainOps(ops.params)
                    result = train(other, fresh, replay, step)
                losses = train(ops, sampler, state, step)
                if step in (99, 100, 101):
                    self.assertEqual(losses, result)
                    self.assertEqual(state.refresh, 1 if step < 100 else 100)
                    torch.testing.assert_close(ops.params, other.params, rtol=0, atol=0)
                    torch.testing.assert_close(state.buffers, replay.buffers, rtol=0, atol=0)
                if step == 100:
                    self.assertAlmostEqual(state.update_l2, .1*state.raw_update_l2, places=14)
        saved = state.state_dict()
        before = ops.params
        with patch.object(zo, "forward", side_effect=[self.x.new_zeros(1, 3), ArithmeticError("minus")]):
            with self.assertRaisesRegex(ArithmeticError, "minus"):
                train(ops, sampler, state, 102)
        self.assertIs(ops.params, before)
        self.assertEqual(state.step, 101)
        torch.testing.assert_close(state.buffers, saved["buffers"], rtol=0, atol=0)
        for bad in (None, dict(saved, refresh=1), dict(saved, step=102),
                    dict(saved, buffers=dict(saved["buffers"], w=self.x.new_empty(3, 7))),
                    dict(saved, buffers=dict(saved["buffers"], b=self.x.new_full((3,), float("nan"))))):
            with self.assertRaisesRegex(ValueError, "momentum"):
                state.restore(bad, before, sampler, 101)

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

    def lr_control(self, *extra):
        report = self.exercise("baseline", "--methods", "lozo", "--lrs", "1e-6", *extra)
        # Simulate the original v1 report from before step_lr was logged.
        for run in report["runs"]:
            for row in run["observations"]:
                row.pop("step_lr")
        study.save_report(self.root / "baseline", report)
        return ["--methods", "lozo", "--lozo-baseline", str(self.root / "baseline"),
                "--decay-after", "2", *extra]

    def test_lr_paired_queries_and_control_unchanged(self):
        flags = self.lr_control("--seeds", "7", "8")
        source = self.root / "baseline/report.json"
        initial = source.read_bytes()
        with patch.object(zo, "forward", wraps=forward) as calls:
            report = self.exercise("lr", *flags)
        self.assertEqual(source.read_bytes(), initial)
        self.assertEqual(calls.call_count, 2 * 2 * (7*3 + 5))
        self.assertEqual([g["new_queries"] for g in report["summary"]], [0, 28, 28, 28, 20])
        self.assertEqual(len(list((self.root / "lr").rglob("*.pt"))), 2*(3*4 + 3))
        for group in report["summary"]:
            self.assertEqual([r["step"] for r in group["curve"]], [2, 4, 6, 7])
            self.assertEqual(len(group["vs_control_pp"]), 2)
        self.assertEqual(report["summary"][0]["pivot"], report["summary"][4]["pivot"])
        report["runs"][-1]["status"] = "running"
        self.assertEqual([g["case"] for g in study.summary(report)], list("ABCD"))

    def test_delayed_fork_matches_training_from_scratch_and_restart(self):
        flags = self.lr_control()
        normal = self.exercise("normal", *flags)
        delayed = normal["runs"][-1]
        rate = lozo_lr.step_lr
        with patch.object(lozo_lr, "step_lr", side_effect=lambda cfg, t: rate(delayed["config"], t)):
            direct = self.exercise("direct", "--methods", "lozo", "--lrs", "1e-6")
        for a, b in zip(delayed["observations"], direct["runs"][0]["observations"], strict=True):
            for k in ("training_subset", "validation", "range_audit", "parameter_delta_l2",
                      "max_abs_lr_c", "step_lr", "cumulative"):
                self.assertEqual(a[k], b[k], k)
        calls = 0

        def interrupt(*args):
            nonlocal calls
            calls += 1
            if calls == 24:  # E has written its first own snapshot at step 4.
                raise KeyboardInterrupt()
            return zo.update(*args)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("restart", *flags)
        with self.assertRaisesRegex(ValueError, "identical settings"):
            self.exercise("restart", *flags, "--resume", "--decay-after", "4")
        with patch.object(study, "update", wraps=zo.update) as calls_after:
            resumed = self.exercise("restart", *flags, "--resume")
        self.assertEqual(calls_after.call_count, 3)
        self.assertEqual(normal["summary"], resumed["summary"])
        last = resumed["runs"][-1]["observations"][-1]
        self.assertEqual(delayed["observations"][-1]["max_abs_lr_c"], last["max_abs_lr_c"])
        self.assertGreaterEqual(last["max_abs_lr_c"], delayed["observations"][0]["max_abs_lr_c"])

    def test_control_rejected_before_training(self):
        flags = self.lr_control()
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.exercise("bad-batch", *flags, "--batch-size", "3")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.exercise("bad-fork", *flags, "--decay-after", "3")
        snap = next((self.root / "baseline").rglob("step-000002.pt"))
        snap.write_bytes(b"bad")
        with patch.object(study, "update") as calls, self.assertRaisesRegex(ValueError, "checksum"):
            self.exercise("bad-hash", *flags)
        calls.assert_not_called()

    def sweep_args(self, *extra):
        # The six-channel, five-token fixture can hit the RSA denominator guard
        # under rank-16 noise. Keep its numerical guard active at a smaller sigma.
        common = ["--step-interval", "100", "--steps", "12", "--sigma", "0.0001", *extra]
        self.exercise("lr", *self.lr_control(*common))
        return [*common, "--methods", "lozo", "--lozo-sweep-from", str(self.root / "lr"),
                "--cosine-steps", "12", "--steps", "10"]

    def test_sweep_real_rank_interval_horizon_and_queries(self):
        flags = self.sweep_args("--seeds", "7", "8")
        path = self.root / "lr/report.json"
        source = path.read_bytes()
        samples = {}

        def trace(*args):
            sampler, step, _, lr = args[-4:]
            out = zo.update(*args)
            key = (sampler.seed, sampler.rank, sampler.interval)
            samples.setdefault(key, []).append((step, lr, sampler.refresh))
            return out

        with patch.object(study, "update", side_effect=trace), patch.object(zo, "forward", wraps=forward) as calls:
            report = self.exercise("sweep", *flags)
        self.assertEqual(path.read_bytes(), source)
        self.assertEqual(calls.call_count, 2*8*10*2)
        self.assertEqual(len(list((self.root / "sweep").rglob("*.pt"))), 2*8*5)
        groups = report["summary"]
        self.assertEqual([g["rank"] for g in groups["ranks"]], list(lozo_sweep.RANKS))
        self.assertEqual([g["interval"] for g in groups["intervals"]], list(lozo_sweep.INTERVALS))
        rank = groups["selected_rank"]
        self.assertEqual(groups["intervals"][2]["final"], lozo_sweep.winner(groups["ranks"])["final"])
        for seed in (7, 8):
            self.assertNotIn((seed, 4, 100), samples)
            for v in (10, 50, 200, 500):
                trace_rows = samples[seed, rank, v]
                self.assertEqual([r[2] for r in trace_rows], [1]*9 + [10 if v == 10 else 1])
                self.assertAlmostEqual(trace_rows[-1][1], 1.4644660940672627e-7, places=18)
        self.assertEqual(len(samples), 16)
        for g in groups["ranks"] + groups["intervals"]:
            self.assertEqual(g["final"]["queries"], 20)
            self.assertEqual(len(g["paired_pp"]), 2)

    def test_sweep_restarts_in_second_stage_and_checks_source(self):
        flags = self.sweep_args()
        direct = self.exercise("direct", *flags)

        def interrupt(*args):
            if args[5].interval == 10 and args[6] == 5:
                raise KeyboardInterrupt()
            return zo.update(*args)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("restart", *flags)
        with patch.object(study, "update", wraps=zo.update) as calls:
            resumed = self.exercise("restart", *flags, "--resume")
        self.assertEqual(calls.call_count, 4*10-4)
        self.assertEqual(direct["summary"], resumed["summary"])
        self.assertEqual(len(resumed["runs"]), 9)
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.exercise("bad-horizon", *flags, "--cosine-steps", "13")
        path = self.root / "lr/report.json"
        source = json.loads(path.read_text())
        path.write_text(json.dumps(source) + " ")
        with self.assertRaisesRegex(ValueError, "identical settings"):
            self.exercise("restart", *flags, "--resume")
        next(r for r in source["runs"] if r["case"] == "D")["observations"][0]["step_lr"] = 1.
        path.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, "incompatible D"):
            self.exercise("bad-source", *flags)

    def test_sweep_excludes_incomplete_rank_and_stops_before_selection(self):
        flags = self.sweep_args()

        def fail_rank(*args):
            if args[5].rank == 2:
                raise ArithmeticError("range")
            return zo.update(*args)

        with patch.object(study, "update", side_effect=fail_rank), self.assertRaises(SystemExit):
            self.exercise("failure", *flags)
        report = json.loads((self.root / "failure/report.json").read_text())
        self.assertEqual(report["status"], "range_failure")
        self.assertIsNone(report["summary"]["selected_rank"])
        self.assertEqual(report["summary"]["intervals"], [])
        self.assertEqual(len(report["runs"]), 5)

    def sigma_batch_args(self):
        # Distinct pixel IDs, with one short tail batch per party at every tested batch size.
        images = np.repeat(self.archive["train"][0][:1], 200, axis=0)
        images[:, 0, 0, 0] = np.arange(200)
        self.archive["train"] = (images, np.arange(200) % 3)
        for i in range(3):
            self.data[f"party-{i}"] = CifarData(self.archive, "train", range(65*i, 65*(i+1)), 4)
        self.data["val"] = CifarData(self.archive, "train", range(195, 200), 4)
        common = ["--step-interval", "100", "--batch-size", "4", "--eval-every-steps", "12"]
        flags = self.lr_control(*common, "--steps", "50")
        self.exercise("lr", *flags, "--decay-after", "12")
        return [*common, "--methods", "lozo", "--steps", "48", "--cosine-steps", "50",
                "--lozo-sigma-batch-from", str(self.root / "lr")]

    def test_sigma_batch_actual_samples_and_replay(self):
        flags = self.sigma_batch_args()
        source = self.root / "lr/report.json"
        original = source.read_bytes()
        seen = {}
        current = None

        def trace(*args):
            nonlocal current
            x, sampler, step, sigma = args[2], args[5], args[6], args[7]
            if step == 1:
                current = (sigma, len(x))
                seen[current] = []
            self.assertEqual((sampler.rank, sampler.interval), (4, 100))
            seen[current].extend(x[:, 0, 0, 0].tolist())
            return zo.update(*args)

        with patch.object(study, "update", side_effect=trace), patch.object(zo, "forward", wraps=forward) as calls:
            direct = self.exercise("sigma", *flags)
        self.assertEqual(calls.call_count, 6*48*2)
        self.assertEqual(original, source.read_bytes())
        groups = direct["summary"]
        sigma = groups["selected_sigma"]
        self.assertEqual(set(seen), {(.0005, 4), (.002, 4)} | {(sigma, b) for b in (8, 16, 32, 64)})
        reference = sorted(seen[.0005, 4])
        self.assertEqual(len(set(reference)), 192)
        for ids in seen.values():
            self.assertEqual(sorted(ids[:192]), reference)
        batches = groups["batches"]
        self.assertEqual([g["matched"]["step"] for g in batches], [48, 24, 12, 6, 3])
        self.assertEqual([g["matched"]["samples"] for g in batches], [192]*5)
        self.assertEqual(batches[-1]["final"]["samples"], 8*195)
        self.assertIn(groups["best_batch_samples"], lozo_sigma_batch.BATCHES)
        self.assertIn(groups["best_batch_steps"], lozo_sigma_batch.BATCHES)

        def interrupt(*args):
            # At bs=32 steps 7-9 consume the single-image tails. Last checkpoint is step 6.
            if len(args[2]) == 32 and args[6] == 10:
                raise KeyboardInterrupt()
            return zo.update(*args)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("restart", *flags)
        with patch.object(study, "update", wraps=zo.update) as calls:
            resumed = self.exercise("restart", *flags, "--resume")
        self.assertEqual(calls.call_count, 48-6+48)
        self.assertEqual(groups, resumed["summary"])
        self.assertEqual(len(resumed["runs"]), 7)

    def test_failed_sigma_does_not_select_or_start_batches(self):
        flags = self.sigma_batch_args()
        with patch.object(study, "update", side_effect=ArithmeticError("range")), self.assertRaises(SystemExit):
            self.exercise("sigma", *flags)
        report = json.loads((self.root / "sigma/report.json").read_text())
        self.assertEqual(report["status"], "range_failure")
        self.assertEqual(len(report["runs"]), 3)
        self.assertIsNone(report["summary"]["selected_sigma"])
        self.assertFalse(report["summary"]["batches"])

    def followup_args(self):
        # Nine examples per party with bs=4 give nine steps per epoch, including three tails.
        images = np.repeat(self.archive["train"][0][:1], 32, axis=0)
        images[:, 0, 0, 0] = np.arange(32)
        self.archive["train"] = (images, np.arange(32) % 3)
        for i in range(3):
            self.data[f"party-{i}"] = CifarData(self.archive, "train", range(9*i, 9*(i+1)), 4)
        self.data["val"] = CifarData(self.archive, "train", range(27, 32), 4)
        common = ["--step-interval", "100", "--batch-size", "4", "--seeds", "7", "8"]
        self.exercise("lr", *self.lr_control(*common, "--steps", "9"))
        short = [*common, "--steps", "4", "--cosine-steps", "9", "--methods", "lozo"]
        self.exercise("batch", *short, "--lozo-sigma-batch-from", str(self.root / "lr"))
        return ([*short, "--lozo-sigma-wide-from", str(self.root / "batch")],
                [*common, "--methods", "lozo", "--steps", "27", "--lozo-length-from", str(self.root / "wide")])

    @patch(__name__ + ".fixture", side_effect=nine_blocks)
    def test_parameter_scope_panel(self, _):
        flags, _ = self.followup_args()
        flags[-2] = "--lozo-scope-from"
        with self.assertRaisesRegex(ValueError, "cosine horizon"):
            self.exercise("bad", *flags, "--cosine-steps", "10")
        with patch.object(study, "update", wraps=zo.update) as updates:
            report = self.exercise("scope", *flags)
        self.assertEqual(updates.call_count, 6*2*4)
        groups = report["summary"]["groups"]
        self.assertEqual([g["case"] for g in groups], list(lozo_scope.CASES))
        self.assertEqual([g["train_blocks"] for g in groups], [72, 36, 40, 48, 60, 48, 42])
        self.assertEqual(groups[0]["trainable_parameters"], report["model_parameters"])
        self.assertEqual(groups[3]["trainable_parameters"], groups[4]["trainable_parameters"])
        self.assertEqual(groups[6]["mean_active"]*4, groups[3]["trainable_parameters"])
        self.assertEqual(report["runs"][1]["observations"][-1]["parameter_delta_l2"]["backbone"], 0.)
        self.assertEqual(report["runs"][0]["source_case"], "s0.002-b4")

        def interrupt(*args, **kwargs):
            if args[6] == 3 and kwargs["phase"]["start"] == 8 and "head.weight" not in kwargs["phase"]["keys"]:
                raise KeyboardInterrupt
            return zo.update(*args, **kwargs)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("paused", *flags)
        partial = json.loads((self.root / "paused/report.json").read_text())
        self.assertIsNone(study.summary(partial)["selected_scope"])
        resumed = self.exercise("paused", *flags, "--resume")
        self.assertEqual(resumed["summary"], report["summary"])
        resumed["runs"][-1]["observations"][-1]["cumulative"]["train_blocks"] += 1
        with self.assertRaisesRegex(ValueError, "block budget"):
            study.summary(resumed)

    def test_guided_panel_reuses_control_and_replays_exactly(self):
        flags, _ = self.followup_args()
        flags[-2] = "--lozo-guided-from"
        with patch.object(zo, "forward", wraps=forward) as calls:
            report = self.exercise("guided", *flags)
        self.assertEqual(calls.call_count, 2*4*2)
        groups = report["summary"]["groups"]
        self.assertEqual([g["case"] for g in groups], ["full", "guided"])
        self.assertEqual(groups[1]["guided_steps"], [3, 3])
        self.assertEqual(groups[1]["final"]["queries"], 8)
        self.assertEqual(len(groups[1]["paired_ce"]), 2)
        self.assertEqual(report["runs"][0]["source_case"], "s0.002-b4")
        self.assertEqual(report["runs"][1]["config"]["alpha"], .5)

        def interrupt(*args, **kwargs):
            if args[6] == 3:
                raise KeyboardInterrupt
            return zo.update(*args, **kwargs)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("paused", *flags)
        partial = json.loads((self.root / "paused/report.json").read_text())
        self.assertIsNone(study.summary(partial)["selected_case"])
        with patch.object(zo, "forward", wraps=forward) as calls:
            resumed = self.exercise("paused", *flags, "--resume")
        self.assertEqual(calls.call_count, 2*(2+4))
        self.assertEqual(report["summary"], resumed["summary"])
        path = report["runs"][1]["observations"][-1]["checkpoint"]
        a, b = [torch.load(self.root / root / path, weights_only=True) for root in ("guided", "paused")]
        torch.testing.assert_close(a["parameters"], b["parameters"], rtol=0, atol=0)
        torch.testing.assert_close(a["momentum"], b["momentum"], rtol=0, atol=0)
        with patch.object(study, "update", side_effect=ArithmeticError("range")), self.assertRaises(SystemExit):
            self.exercise("failed", *flags)
        failed = json.loads((self.root / "failed/report.json").read_text())
        self.assertIsNone(failed["summary"]["selected_case"])

    def test_paired_momentum_budget_and_exact_midwindow_resume(self):
        flags, _ = self.followup_args()
        flags[-2] = "--lozo-momentum-from"
        with self.assertRaisesRegex(ValueError, "cosine horizon"):
            self.exercise("bad", *flags, "--cosine-steps", "10")
        with patch.object(zo, "forward", wraps=forward) as calls:
            report = self.exercise("momentum", *flags)
        self.assertEqual(calls.call_count, 2*2*4*2)
        groups = report["summary"]["groups"]
        self.assertEqual([g["case"] for g in groups], ["full", "momentum", "nesterov"])
        self.assertEqual(report["runs"][0]["source_case"], "s0.002-b4")
        for g in groups:
            self.assertEqual(g["final"]["queries"], 8)
            self.assertEqual(g["final"]["samples"], 16)
            self.assertGreater(g["displacement_l2"], 0)
        for g in groups[1:]:
            self.assertGreater(g["mean_update_l2"], 0)
            self.assertGreater(g["mean_raw_update_l2"], 0)

        def interrupt(*args, **kwargs):
            if args[6] == 3 and kwargs["momentum"].lookahead:
                raise KeyboardInterrupt
            return zo.update(*args, **kwargs)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("paused", *flags)
        partial = json.loads((self.root / "paused/report.json").read_text())
        self.assertIsNone(study.summary(partial)["selected_case"])
        resumed = self.exercise("paused", *flags, "--resume")
        self.assertEqual(report["summary"], resumed["summary"])
        for a, b in zip(report["runs"], resumed["runs"]):
            if a.get("source_case"):
                self.assertEqual(a, b)
                continue
            end = a["observations"][-1]
            first = torch.load(self.root / "momentum" / end["checkpoint"], weights_only=True)
            second = torch.load(self.root / "paused" / b["observations"][-1]["checkpoint"], weights_only=True)
            torch.testing.assert_close(first["parameters"], second["parameters"], rtol=0, atol=0)
            torch.testing.assert_close(first["momentum"], second["momentum"], rtol=0, atol=0)
            self.assertEqual(sum(v.numel() for v in first["momentum"]["buffers"].values()),
                             report["momentum_elements"])
        with patch.object(study, "update", side_effect=ArithmeticError("range")), self.assertRaises(SystemExit):
            self.exercise("failed", *flags)
        failed = json.loads((self.root / "failed/report.json").read_text())
        self.assertIsNone(failed["summary"]["selected_case"])
        self.assertEqual(len(failed["summary"]["groups"]), 1)

    def test_wide_sigma_pairing_failures_and_reference(self):
        flags, _ = self.followup_args()
        source = self.root / "batch/report.json"
        original = source.read_bytes()
        with patch.object(study, "update", wraps=zo.update) as updates:
            report = self.exercise("wide", *flags)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual([u.args[7] for u in updates.call_args_list],
                         [s for s in (.003, .005, .008, .01) for _ in range(8)])
        groups = report["summary"]["groups"]
        self.assertEqual([g["sigma"] for g in groups], list(lozo_followup.SIGMAS))
        self.assertEqual(groups[0]["final"], json.loads(original)["summary"]["sigmas"][-1]["final"])
        for group in groups:
            self.assertEqual(group["final"]["queries"], 8)
            self.assertEqual(len(group["paired_pp"]), 2)
            self.assertEqual(len(group["abs_c_above_8"]), 2)
            self.assertGreater(group["mean_abs_delta"], 0)

        def fail_one_seed(*args):
            if args[5].seed == 7 and args[7] == .008:
                raise ArithmeticError("range")
            return zo.update(*args)

        with patch.object(study, "update", side_effect=fail_one_seed), self.assertRaises(SystemExit):
            self.exercise("failure", *flags)
        failed = json.loads((self.root / "failure/report.json").read_text())
        self.assertEqual(failed["status"], "range_failure")
        self.assertEqual([g["sigma"] for g in failed["summary"]["groups"]], [.002, .003, .005, .01])
        with self.assertRaisesRegex(ValueError, "cosine horizon"):
            self.exercise("wrong", *flags, "--cosine-steps", "10")

    def test_length_horizons_and_exact_prefix_continuation(self):
        wide, length = self.followup_args()
        sigma = self.exercise("wide", *wide)["summary"]["selected_sigma"]
        with patch.object(study, "update", wraps=zo.update) as updates:
            report = self.exercise("length", *length)
        self.assertEqual(updates.call_count, 2*(9-4+18+27))
        self.assertEqual(report["options"]["sigma"], sigma)
        groups = report["summary"]["groups"]
        self.assertEqual([g["final"]["samples"] for g in groups], [16, 27, 54, 81])
        self.assertEqual([g["final"]["queries"] for g in groups], [8, 18, 36, 54])
        self.assertIn(report["summary"]["selected_target_step"], (4, 9, 18, 27))
        for run in report["runs"]:
            horizon = run["config"]["steps"]
            self.assertEqual(horizon, 9 if run["case"] == "prefix" else run["target_step"])
            self.assertEqual(run["config"]["sigma"], sigma)
            for row in run["observations"]:
                self.assertEqual(row["step_lr"], lozo_lr.step_lr(run["config"], row["step"]))
            for step in range(9, run["target_step"]+1, 9):
                self.assertIn(step, [row["step"] for row in run["observations"]])

        # Independent uninterrupted replay of the one-epoch arm, including non-full batches.
        run = next(r for r in report["runs"] if r["case"] == "epoch-1")
        spec, params = fixture()
        ops = AccuracyPlainOps(params)
        sampler = zo.Directions("lozo", run["seed"], 4, 100)
        batches = study.training_stream(self.data, SimpleNamespace(batch_size=4), run["seed"], 0)
        for step in range(1, 10):
            _, _, x, y = next(batches)
            zo.update(spec, ops, x, y, x.new_zeros(4, 6), sampler, step, sigma,
                      lozo_lr.step_lr(run["config"], step))
        path = self.root / "length" / run["observations"][-1]["checkpoint"]
        saved = torch.load(path, weights_only=True)
        for name, value in zip(saved["names"], saved["parameters"], strict=True):
            self.assertTrue(torch.equal(value, ops.params[name]), name)

    def test_followup_resume_and_reject_changed_prefix(self):
        wide, length = self.followup_args()
        self.exercise("wide", *wide)
        direct = self.exercise("length", *length)

        def interrupt(*args):
            if args[6] == 10:
                raise KeyboardInterrupt()
            return zo.update(*args)

        with patch.object(study, "update", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.exercise("restart", *length)
        partial = json.loads((self.root / "restart/report.json").read_text())
        self.assertIsNone(study.summary(partial)["selected_target_step"])
        with patch.object(study, "update", wraps=zo.update) as updates:
            resumed = self.exercise("restart", *length, "--resume")
        self.assertEqual(updates.call_args_list[0].args[6], 10)
        self.assertEqual(resumed["summary"], direct["summary"])
        prefix = Path(direct["runs"][0]["observations"][-1]["checkpoint"])
        prefix.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "prefix checkpoint checksum"):
            self.exercise("corrupt", *length)
