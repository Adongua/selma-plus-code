"""Separate plaintext follow-ups for a saved grid FoT panel."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import torch

from .grid_fot import save_report
from .grid_replay import Panel, replay
from .train import emit


FORMAT = "grid_followup_v1"
POLICIES = ("fixed-0.03", "fixed-0.01", "fixed-0.003", "cosine-0.03", "cosine-0.01")


def summary(report, step=None):
    """Use all seeds at each fixed endpoint. Do not impute failed arms."""
    results = []
    for method in report["methods"]:
        seeds = report["seeds"]
        rows = []
        for seed in map(str, seeds):
            cases = report["runs"][method].get(seed, {})
            if step is not None:
                cases = {case: point for case in cases for point in report["traces"][seed][case]
                         if point["step"] == step}
            rows.append(cases)
        control = report["control"]
        if not all(control in r for r in rows):
            continue
        for name in rows[0]:
            if not all(name in r for r in rows):
                continue
            vals = [r[name]["validation"] for r in rows]
            acc = [v["top1"] for v in vals]
            diffs = [100*(a-r[control]["validation"]["top1"]) for a, r in zip(acc, rows)]
            results.append(dict(method=method, case=name, step=rows[0][name]["step"],
                                mean_top1=statistics.mean(acc),
                                std_top1=statistics.stdev(acc) if len(acc) > 1 else None,
                                mean_loss=statistics.mean(v["loss"] for v in vals),
                                mean_rms=statistics.mean(r[name]["prompt_rms"] for r in rows),
                                vs_control_pp=statistics.mean(diffs), paired_pp=diffs,
                                vs_initial_pp=100*(statistics.mean(acc)-report["initial"]["top1"])))
    return results


def show(report):
    ref = report["initial"]
    print(f'{report["stage"]} | {report["status"]} | 种子 {report["seeds"]} | 对照 {report["control"]}')
    print(f'无提示 | 验证样本 {ref["samples"]} | Top-1 {ref["top1"]:.2%} | CE {ref["loss"]:.6f}')
    if report["status"] == "running":
        print("最近进度", report.get("progress", "准备中"))
        if report["stage"] == "scale":
            done = sum(1 for by_seed in report["runs"].values() for cases in by_seed.values()
                       for row in cases.values() if row["evaluation_queries"])
            print(f'已评估 {done}/{5*len(report["methods"])*len(report["seeds"])} 组缩放提示')
    for error in report["failures"]:
        print("数值越界", error)
    for row in summary(report):
        diffs = ", ".join(f"{v:+.2f}" for v in row["paired_pp"])
        print(f'{row["method"]:<10} {row["case"]:<15} | 步数 {row["step"]} | Top-1 {row["mean_top1"]:.2%} | '
              f'CE {row["mean_loss"]:.6f} | RMS {row["mean_rms"]:.6f} | '
              f'较无提示 {row["vs_initial_pp"]:+.2f} pp | 较对照 {row["vs_control_pp"]:+.2f} pp [{diffs}]')
    if report["stage"] == "scale":
        for method in report["methods"]:
            runs = list(report["runs"][method].values())
            if len(runs) == len(report["seeds"]) and all("early-rms" in r for r in runs):
                def change(metric):
                    return statistics.mean(r["early-rms"]["validation"][metric] -
                                           r["early"]["validation"][metric] for r in runs)
                print(f'{method} | 相同幅度下，末步方向相对早期方向 | '
                      f'Top-1 {100*change("top1"):+.2f} pp | CE {change("loss"):+.6f}')


def finish(root, report):
    report["summary"] = summary(report)
    report["status"] = "range_failure" if report["failures"] else "completed"
    if report["stage"] != "scale":
        first = report["traces"][str(report["seeds"][0])][report["control"]]
        curves = [row for point in first for row in summary(report, point["step"])]
        with (root / "curves.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case", "step", "training_batch_queries", "mean_top1", "std_top1",
                             "mean_loss", "mean_rms", "vs_control_pp", "vs_initial_pp"))
            for row in curves:
                writer.writerow((row["case"], row["step"], row["step"]*2, row["mean_top1"],
                                 row["std_top1"], row["mean_loss"], row["mean_rms"],
                                 row["vs_control_pp"], row["vs_initial_pp"]))
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "seed", "case", "step", "scale", "prompt_rms", "val_top1", "val_ce",
                         "correct_to_wrong", "wrong_to_correct", "new_train_queries", "new_eval_queries"))
        for method, by_seed in report["runs"].items():
            for seed, cases in by_seed.items():
                for case, row in cases.items():
                    v = row["validation"]
                    writer.writerow((method, seed, case, row["step"], row.get("scale"), row["prompt_rms"],
                                     v["top1"], v["loss"], v["correct_to_wrong"], v["wrong_to_correct"],
                                     row.get("new_train_queries", 0), row["evaluation_queries"]))
    save_report(root, report)
    show(report)
    if report["failures"]:
        raise SystemExit("Incomplete arms were excluded from paired comparisons.")


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scale", "lr", "directions", "blocks", "decay"))
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--policy", choices=POLICIES, default=POLICIES[0])
    args = p.parse_args(argv)
    if args.log_every <= 0:
        p.error("log interval must be positive")
    if args.stage in ("lr", "scale") and args.policy != POLICIES[0]:
        p.error("--policy only applies to directions, blocks or decay")
    return args


@torch.no_grad()
def main(argv=None):
    args = parse(argv)
    root, stage = args.output, args.stage
    if args.status:
        if not (root / "report.json").is_file():
            raise SystemExit(f"尚无阶段报告，加载数据和核对无提示基线后将写入 {root}")
        show(json.loads((root / "report.json").read_text()))
        return
    if root.exists() and not args.resume:
        raise FileExistsError("choose another output or resume the same run with --resume")
    panel = Panel(args.panel)
    methods = ["grid-r16", "random-r16"] if stage == "scale" else ["grid-r16"]
    a = panel.a
    if a.lr != .03:
        raise ValueError("use the original fixed 0.03 panel")
    control = "1.00" if stage == "scale" else args.policy
    config = dict(format=FORMAT, stage=stage, source_sha256=panel.digest, methods=methods,
                  seeds=a.seeds, control=control, steps=a.steps, hashes=panel.report["hashes"])
    if args.resume:
        report = json.loads((root / "report.json").read_text())
        if any(report.get(k) != v for k, v in config.items()):
            raise ValueError("cannot resume against a different input panel or policy")
    else:
        root.mkdir(parents=True, mode=0o700)
        report = dict(**config, initial=panel.initial, initial_range_audit=panel.initial_audit,
                      status="running", runs={m: {} for m in methods}, failures=[],
                      source=str(panel.root.resolve()), scope="plaintext validation only")
        save_report(root, report)

    def save():
        save_report(root, report)

    for seed in a.seeds:
        for method in methods:
            run, matrix = panel.basis_for(method, seed)
            rows = report["runs"][method].setdefault(str(seed), {})
            report["progress"] = dict(seed=seed, method=method)
            save()
            if stage == "scale":
                replay(panel, run, matrix, rows, save)
            else:
                from .grid_updates import train_cases
                train_cases(panel, run, matrix, args, report, rows, save, POLICIES)
    finish(root, report)


if __name__ == "__main__":
    main()
