"""Compare nested grid prompts at a fixed two-forward training budget."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from hattention.student_checkpoint import file_sha256
from . import grid_extend as previous, grid_followup as study, grid_updates as zo
from .grid_fot import grid_bank, save_report
from .grid_replay import Panel, check_replay, tensor_hash
from .train import emit


GROUP = "grid"
CONTROL = "cyclic-64"
NEW_CASES = tuple(zo.Case(f"cyclic-{width}", previous.POLICY, blocks=width // 16)
                  for width in (128, 256))


def wider_bank(spec, seed):
    """Preserve the old QR exactly. Only orthogonalize the new 4x4 templates."""
    grid = tuple(spec["grid"])
    dim = spec["dim"]
    if dim * math.prod(min(n, 4) for n in grid) < 256:
        raise ValueError("grid cannot support 256 independent templates")
    prefix = grid_bank(spec, seed)
    # Separate public stream, independent of the sample and perturbation RNGs.
    rng = torch.Generator().manual_seed(seed + 1_000_101)
    bank = prefix
    for _ in range(3):
        raw = torch.randn(64, dim, 4, 4, generator=rng, dtype=torch.float64)
        up = F.interpolate(raw, size=grid, mode="bilinear", align_corners=False)
        extra = up.permute(0, 2, 3, 1).reshape(64, -1).T
        extra = extra - bank @ (bank.T @ extra)
        q, r = torch.linalg.qr(extra, mode="reduced")
        bank = torch.cat((bank, q * r.diag().sign()), dim=1)
    err = (bank.T @ bank - torch.eye(256, dtype=bank.dtype)).abs().max().item()
    if not torch.equal(bank[:, :64], prefix) or not math.isfinite(err) or err > 1e-10:
        raise ValueError(f"invalid nested basis for seed {seed}, max Gram error {err}")
    return bank, err


def controls(panel, folder, steps):
    """Read the paired endpoints and their curves, never their optimizer as a warm start."""
    path = folder / "report.json"
    src = json.loads(path.read_text())
    a = panel.a
    expected = dict(format="grid_extend_v1", stage="extend", status="completed",
                    steps=steps, start_step=a.steps, control=previous.POLICY,
                    seeds=a.seeds, hashes=panel.report["hashes"], source_sha256=panel.digest,
                    failures=[])
    for key, value in expected.items():
        if src.get(key) != value:
            raise ValueError(f"mismatched {key} in {path}")
    check_replay(panel.initial, src["initial"])
    eval_steps = [*range(a.eval_every_steps, steps, a.eval_every_steps), steps]
    runs, traces, bases = {}, {}, {}
    for seed in a.seeds:
        key = str(seed)
        runs[key], traces[key] = {}, {}
        bank, err = wider_bank(panel.spec, seed)
        base_run, _ = panel.basis_for(previous.METHOD, seed)
        hashes = {str(n): tensor_hash(bank[:, :n]) for n in (16, 64, 128, 256)}
        if hashes["16"] != base_run["basis_sha256"]:
            raise ValueError("16-D grid prefix changed")
        for case in previous.CASES:
            name = case.name
            # A short original run may have an extra off-schedule endpoint.
            # Only compare validation points common to all four widths.
            trace = [p for p in src["traces"][key][name] if p["step"] in eval_steps]
            end = src["runs"][previous.METHOD][key][name]
            if ([p["step"] for p in trace] != eval_steps or end["case"] != asdict(case)
                    or any(end[k] != v for k, v in trace[-1].items())):
                raise ValueError(f"incomplete control {seed}/{name}")
            for point in trace:
                t = point["step"]
                counts = [(t + case.blocks - i - 1) // case.blocks for i in range(case.blocks)]
                if (point["block_updates"] != counts or point["queries"] != 2*t
                        or point["lr"] != .01 or point["validation"]["samples"] != a.val_samples):
                    raise ValueError(f"invalid control budget {seed}/{name}/{t}")
                point["checkpoint"] = str(folder / point["checkpoint"])
            meta = zo.checkpoint_config(panel, seed, case, bank[:, :16*case.blocks])
            state, _ = zo.restore(folder, trace, meta, zo.BatchPromptOps(panel.params, panel.allow))
            if state["counts"] != end["block_updates"] or state["samples"] != end["samples"]:
                raise ValueError(f"inconsistent control state {seed}/{name}")
            traces[key][name] = trace
            runs[key][name] = dict(end, checkpoint=trace[-1]["checkpoint"], reused_from=str(folder),
                                   new_train_queries=0, evaluation_queries=0)
        if runs[key][CONTROL]["samples"] != runs[key][previous.POLICY]["samples"]:
            raise ValueError(f"unpaired sample counts for seed {seed}")
        bases[key] = dict(prefix_sha256=hashes, max_gram_error=err)
        emit("controls_verified", seed=seed, steps=steps, **bases[key])
    return runs, traces, bases


def peak_results(report):
    """Use a single common step across seeds. The endpoint remains the primary metric."""
    peaks = {}
    for point in report["traces"][str(report["seeds"][0])][CONTROL]:
        for row in study.summary(report, point["step"]):
            old = peaks.get(row["case"])
            if old is None or (row["mean_top1"], -row["mean_loss"]) > (old["mean_top1"], -old["mean_loss"]):
                peaks[row["case"]] = row
    return peaks


def show_peaks(report):
    for case, row in report.get("validation_peaks", {}).items():
        print(f'{case:<12} | 最高平均验证 Top-1 {row["mean_top1"]:.2%} | '
              f'第 {row["step"]} 步 | CE {row["mean_loss"]:.6f}')


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    default = Path.home() / "home/tmp/fot-grid-paired-v1"
    p.add_argument("--panel", type=Path, default=os.getenv("GRID_OUT", str(default)))
    p.add_argument("--followup", type=Path, default=os.getenv("FOLLOWUP_OUT"))
    p.add_argument("--steps", type=int, default=4800, help="must match the completed extend run")
    p.add_argument("--output", type=Path)
    p.add_argument("--log-every", type=int, default=100)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--check", action="store_true", help="verify inputs and bases without training")
    args = p.parse_args(argv)
    if min(args.log_every, args.steps) < 1:
        p.error("step counts must be positive")
    args.followup = (args.followup or Path(f"{args.panel}-followup")).resolve()
    args.output = (args.output or args.followup / f"width-{args.steps}").resolve()
    return args


@torch.no_grad()
def main(argv=None):
    args = parse(argv)
    root = args.output
    path = root / "report.json"
    if args.status:
        if not path.is_file():
            raise SystemExit(f"尚无报告，输入及基底校验通过后将写入 {path}")
        report = json.loads(path.read_text())
        study.show(report)
        show_peaks(report)
        return
    if root.exists() and not (args.resume or args.check):
        raise FileExistsError(f"{root} exists. Use --status or --resume")

    source = args.followup / f"extend-{args.steps}"
    panel = Panel(args.panel)
    runs, traces, bases = controls(panel, source, args.steps)
    a = panel.a
    config = dict(format="grid_width_v1", stage="width", seeds=a.seeds, methods=[GROUP],
                  control=CONTROL, steps=args.steps, source_sha256=panel.digest,
                  extend_sha256=file_sha256(source / "report.json"), hashes=panel.report["hashes"],
                  batch_size=a.batch_size, sigma=a.sigma, epsilon=a.epsilon, policy=previous.POLICY,
                  eval_every_steps=a.eval_every_steps, active=16, cases=[asdict(c) for c in NEW_CASES],
                  basis_hashes={k: v["prefix_sha256"] for k, v in bases.items()})
    emit("width_plan", output=str(root), steps=args.steps, seeds=a.seeds, batch_size=a.batch_size,
         eval_every_steps=a.eval_every_steps, sigma=a.sigma, policy=previous.POLICY,
         planned_training_batch_queries=2*args.steps*len(a.seeds)*len(NEW_CASES))
    if args.check:
        return
    if args.resume:
        report = json.loads(path.read_text())
        if any(report.get(k) != v for k, v in config.items()):
            raise ValueError("changed width study inputs or bases")
        if report["status"] != "running":
            study.show(report)
            show_peaks(report)
            if report["failures"]:
                raise SystemExit("A range check failed in this run")
            return
    else:
        root.mkdir(mode=0o700, parents=True)
        report = dict(**config, status="running", scope="plaintext validation only",
                      initial=panel.initial, initial_range_audit=panel.initial_audit,
                      basis_checks=bases, runs={GROUP: runs}, traces=traces, progress={}, failures=[])

    def save():
        save_report(root, report)

    save()
    a.steps = args.steps
    for seed in a.seeds:
        key = str(seed)
        rows = report["runs"][GROUP][key]
        pending = [c for c in NEW_CASES if c.name not in rows and not any(
            f["seed"] == seed and f["case"] == c.name for f in report["failures"])]
        if not pending:
            continue
        bank, _ = wider_bank(panel.spec, seed)
        for case in pending:
            width = case.blocks * 16
            matrix = bank[:, :width].to(a.device)
            if tensor_hash(matrix) != config["basis_hashes"][key][str(width)]:
                raise ValueError("basis changed after verification")
            report["progress"] = dict(seed=seed, case=case.name, step=0)
            try:
                row = zo.train_one(panel, seed, matrix, case, args, report, save)
            except ArithmeticError as exc:
                failure = dict(**report["progress"], error=str(exc))
                report["failures"].append(failure)
                emit("range_failure", **failure)
            else:
                if row["samples"] != rows[CONTROL]["samples"] or row["queries"] != 2*a.steps:
                    raise ValueError("training budget differs from the control")
                rows[case.name] = row
            save()
    report["validation_peaks"] = peak_results(report)
    study.finish(root, report)
    show_peaks(report)


if __name__ == "__main__":
    main()
