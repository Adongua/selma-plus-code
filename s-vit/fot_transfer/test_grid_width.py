"""Offline checks for the paired 16/64/128/256 grid comparison."""
import csv
import json
import unittest
from unittest.mock import patch

import torch

from . import grid_width as width, grid_updates as zo, test_grid_followup as fixtures
from .grid_fot import grid_bank
from training.model import fixture, forward


def wide_fixture():
    # Keep the public test transformer small, with room for 256 grid columns.
    spec, params = fixture()
    spec.update(dim=18, grid=[4, 4], patches=16, image_shape=[3, 8, 8])
    for name, value in params.items():
        params[name] = value.repeat(*(3 if n in (6, 18) else 1 for n in value.shape))
    params["pos"] = params["pos"][:, :1].expand(1, 17, 18)
    return spec, params


class BankTests(unittest.TestCase):
    def test_nested_and_local_rng(self):
        torch.set_num_threads(1)
        spec = dict(grid=[8, 8], dim=20)
        state = torch.get_rng_state()
        bank, err = width.wider_bank(spec, 3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertLess(err, 1e-11)
        self.assertTrue(torch.equal(bank[:, :64], grid_bank(spec, 3)))
        self.assertTrue(torch.equal(bank, width.wider_bank(spec, 3)[0]))
        self.assertFalse(torch.equal(bank[:, 64:], width.wider_bank(spec, 4)[0][:, 64:]))
        with self.assertRaisesRegex(ValueError, "independent"):
            width.wider_bank(dict(grid=[4, 4], dim=6), 3)


class WidthTests(unittest.TestCase):
    def setUp(self):
        # Build real source reports and snapshots through the earlier entry points.
        model = patch.object(fixtures, "model", wide_fixture)
        model.start()
        self.addCleanup(model.stop)
        inputs = fixtures.StudyTests()
        self.addCleanup(inputs.doCleanups)
        inputs.setUp()
        inputs.exercise("lr")
        inputs.exercise("blocks", "--policy", "fixed-0.01")
        self.root = inputs.root
        self.args = ["--panel", str(inputs.source), "--followup", str(inputs.root), "--steps", "32"]
        width.previous.main(self.args)
        self.source = self.root / "extend-32"

    def run_panel(self, *args, dest="width-32"):
        path = self.root / dest
        width.main([*self.args, "--output", str(path), *args])
        return json.loads((path / "report.json").read_text())

    def test_budget_and_paired_curves(self):
        saved = (self.source / "report.json").read_bytes()
        with patch.object(zo, "forward", wraps=forward) as calls:
            width.main([*self.args, "--check"])
            self.assertFalse((self.root / "width-32").exists())
            self.assertEqual(calls.call_count, 0)
            result = self.run_panel()
            self.assertEqual(calls.call_count, 2 * 32 * 2 * 2)
            for plus, minus in zip(calls.call_args_list[::2], calls.call_args_list[1::2]):
                self.assertIs(plus.args[2], minus.args[2])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["control"], "cyclic-64")
        self.assertEqual((self.source / "report.json").read_bytes(), saved)
        self.assertEqual(len(result["summary"]), 4)
        self.assertEqual(len(result["validation_peaks"]), 4)
        for seed, rows in result["runs"][width.GROUP].items():
            for case in width.previous.CASES:
                self.assertEqual(rows[case.name]["new_train_queries"], 0)
            for case in width.NEW_CASES:
                row = rows[case.name]
                self.assertEqual(row["new_train_queries"], 64)
                self.assertEqual(row["block_updates"], [32 // case.blocks] * case.blocks)
                self.assertEqual(row["samples"], rows[width.CONTROL]["samples"])
                snap = torch.load(self.root / "width-32" / row["checkpoint"], weights_only=True)
                meta = snap["metadata"]
                self.assertEqual(meta["active"], 16)
                self.assertEqual(meta["trainable"], 16*case.blocks)
                self.assertEqual(meta["basis_sha256"], result["basis_hashes"][seed][str(16*case.blocks)])
                first = result["traces"][seed][case.name][0]
                state = torch.load(self.root / "width-32" / first["checkpoint"], weights_only=True)["state"]
                for k in ("z", "m", "v"):
                    self.assertEqual(state[k][48:].count_nonzero().item(), 0)
            t = result["traces"][seed]
            self.assertEqual(t["cyclic-128"][0]["validation"], t["cyclic-256"][0]["validation"])
        with (self.root / "width-32/curves.csv").open() as f:
            curves = list(csv.DictReader(f))
        self.assertEqual(len(curves), 4 * 11)
        self.assertNotIn("7", {p["step"] for p in curves})
        self.assertTrue(all(int(p["training_batch_queries"]) == 2*int(p["step"]) for p in curves))
        with self.assertRaises(FileExistsError):
            self.run_panel()
        with patch.object(zo, "estimate", side_effect=AssertionError("unexpected training")):
            self.run_panel("--status")
            self.run_panel("--resume")

    def test_resume_matches_continuous(self):
        direct = self.run_panel()
        original = zo.estimate

        def interrupted(*args):
            if args[2].shape[1] == 256 and args[7] == 14:
                raise KeyboardInterrupt
            return original(*args)

        with patch.object(zo, "estimate", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_panel(dest="partial")
        with patch.object(zo, "estimate", wraps=original) as calls:
            resumed = self.run_panel("--resume", dest="partial")
            self.assertEqual(calls.call_args_list[0].args[7], 13)
            self.assertEqual(calls.call_count, 32 - 12 + 2 * 32)
        self.assertEqual(direct["summary"], resumed["summary"])
        self.assertEqual(direct["validation_peaks"], resumed["validation_peaks"])
        for seed in direct["traces"]:
            for case in width.NEW_CASES:
                a = direct["traces"][seed][case.name][-1]
                b = resumed["traces"][seed][case.name][-1]
                for key in ("validation", "range_audit", "block_updates", "mean_perturbed_ce"):
                    self.assertEqual(a[key], b[key])

    def test_invalid_input_and_range_failure(self):
        with patch.object(zo, "estimate", side_effect=ArithmeticError("range")), self.assertRaises(SystemExit):
            self.run_panel()
        report = json.loads((self.root / "width-32/report.json").read_text())
        self.assertEqual(report["status"], "range_failure")
        self.assertEqual(len(report["failures"]), 4)
        self.assertEqual(len(report["summary"]), 2)
        f = self.source / "report.json"
        original = f.read_text()
        source = json.loads(original)
        source["source_sha256"] = "changed"
        f.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            width.main([*self.args, "--check"])
        f.write_text(original)
        snap = self.source / "4/cyclic-64/step-000032.pt"
        self.assertTrue(snap.is_file())
        snap.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            width.main([*self.args, "--check"])


if __name__ == "__main__":
    unittest.main()
