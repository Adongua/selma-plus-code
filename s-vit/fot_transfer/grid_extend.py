"""Continue the paired fixed-0.01 and cyclic-64 plaintext runs without overwriting them.

Run from the repository root with s-vit on PYTHONPATH:
    python -u -m fot_transfer.grid_extend --steps 4800
The target is an absolute step count. Use --resume after interruption.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from fot_transfer import grid_followup as study, grid_updates as zo
from fot_transfer.grid_fot import grid_bank, save_report
from fot_transfer.grid_replay import Panel
from fot_transfer.train import emit
from hattention.student_checkpoint import file_sha256


METHOD = "grid-r16"
POLICY = "fixed-0.01"
CASES = (zo.Case(POLICY, POLICY), zo.Case("cyclic-64", POLICY, blocks=4))


def read_source(panel, folder):
    path = folder / "blocks" / "report.json"
    src = json.loads(path.read_text())
    if (src["format"] != study.FORMAT or src["stage"] != "blocks"
            or src["status"] != "completed" or src["control"] != POLICY
            or src["seeds"] != panel.a.seeds or src["source_sha256"] != panel.digest
            or src["steps"] != panel.a.steps or src["failures"]):
        raise ValueError("Expected completed fixed-0.01 blocks from the same panel")
    matrices = {}
    for seed in panel.a.seeds:
        _, first = panel.basis_for(METHOD, seed)
        bank = grid_bank(panel.spec, seed).to(panel.a.device)
        if not torch.equal(first, bank[:, :16]):
            raise ValueError("Grid basis prefix mismatch")
        matrices[seed] = (first, bank)
        for case, matrix in zip(CASES, matrices[seed]):
            trace = src["traces"][str(seed)][case.name]
            last = trace[-1]
            endpoint = src["runs"][METHOD][str(seed)][case.name]
            if (last["step"] != panel.a.steps or last["sha256"] != endpoint["sha256"]
                    or last["queries"] != 2 * panel.a.steps):
                raise ValueError("Incomplete source trace")
            # The blocks panel reuses its 16-D control from the sibling lr directory.
            origin = folder / ("lr" if case.blocks == 1 else "blocks")
            for row in trace:
                row["checkpoint"] = str(origin / row["checkpoint"])
            meta = zo.checkpoint_config(panel, seed, case, matrix)
            state, step = zo.restore(origin, trace, meta, zo.BatchPromptOps(panel.params, panel.allow))
            expected = [(step + case.blocks - 1 - i) // case.blocks for i in range(case.blocks)]
            if state["counts"] != expected or state["samples"] != last["samples"]:
                raise ValueError("Unexpected block or sample counters")
    return src["traces"], matrices, file_sha256(path)


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    default = Path.home() / "home/tmp/fot-grid-paired-v1"
    p.add_argument("--panel", type=Path, default=os.getenv("GRID_OUT", str(default)))
    p.add_argument("--followup", type=Path, default=os.getenv("FOLLOWUP_OUT"))
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--log-every", type=int, default=100)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = p.parse_args(argv)
    folder = (args.followup or Path(f"{args.panel}-followup")).resolve()
    root = args.output = folder / f"extend-{args.steps}"
    if args.status:
        study.show(json.loads((root / "report.json").read_text()))
        return
    if root.exists() and not args.resume:
        p.error(f"{root} exists. Use --status or --resume")
    panel = Panel(args.panel)
    start = panel.a.steps
    if args.steps <= start or args.log_every < 1:
        p.error(f"Expected --steps > {start} and positive --log-every")
    traces, matrices, source_hash = read_source(panel, folder)
    config = dict(format="grid_extend_v1", stage="extend", steps=args.steps,
                  start_step=start, seeds=panel.a.seeds, methods=[METHOD], control=POLICY,
                  source_sha256=panel.digest, blocks_sha256=source_hash, hashes=panel.report["hashes"])
    if args.resume:
        report = json.loads((root / "report.json").read_text())
        if any(report.get(k) != v for k, v in config.items()):
            raise ValueError("Continuation inputs changed")
        if report["status"] != "running":
            study.show(report)
            if report["failures"]:
                raise SystemExit("A range check failed in this run")
            return
    else:
        root.mkdir(mode=0o700)
        report = dict(**config, initial=panel.initial, initial_range_audit=panel.initial_audit,
                      status="running", scope="plaintext validation only", traces=traces,
                      runs={METHOD: {str(s): {} for s in panel.a.seeds}}, failures=[], progress={})

    def save():
        save_report(root, report)

    save()
    # Both arms have a constant rate, independent of the training horizon.
    panel.a.steps = args.steps
    for seed in panel.a.seeds:
        rows = report["runs"][METHOD][str(seed)]
        for case, matrix in zip(CASES, matrices[seed]):
            if case.name in rows or any(f["seed"] == seed and f["case"] == case.name
                                        for f in report["failures"]):
                continue
            report["progress"] = dict(seed=seed, case=case.name, step=start)
            try:
                row = zo.train_one(panel, seed, matrix, case, args, report, save)
            except ArithmeticError as exc:
                failure = dict(**report["progress"], error=str(exc))
                report["failures"].append(failure)
                emit("range_failure", **failure)
            else:
                row["new_train_queries"] = 2 * (args.steps - start)
                trace = report["traces"][str(seed)][case.name]
                row["evaluation_queries"] = sum(point["validation"]["batch_queries"]
                                                for point in trace if point["step"] > start)
                rows[case.name] = row
            save()
    study.finish(root, report)


if __name__ == "__main__":
    main()
