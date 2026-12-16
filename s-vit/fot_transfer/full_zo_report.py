"""Show paired full-model ZO results, including partial reports. No torch dependency."""
import argparse
import json
import statistics
from pathlib import Path

if __package__:
    from . import lozo_guidance_report, lozo_momentum_report
    from . import lozo_followup, lozo_lr, lozo_scope, lozo_sigma_batch, lozo_signal_report, lozo_sweep
else:  # Allow inspecting a report directly with python path/to/full_zo_report.py.
    import lozo_followup
    import lozo_guidance_report
    import lozo_lr
    import lozo_momentum_report
    import lozo_scope
    import lozo_sigma_batch
    import lozo_signal_report
    import lozo_sweep


FORMAT = "cifar10_full_zo_sgd_v1"


def summary(report):
    """Report only completed, seed-matched final steps. Keep failures visible."""
    if report["format"] in lozo_momentum_report.PANELS:
        return lozo_momentum_report.summary(report)
    if report["format"] == lozo_scope.FORMAT:
        return lozo_scope.summary(report)
    if report["format"] in (lozo_followup.WIDE, lozo_followup.LENGTH):
        return lozo_followup.summary(report)
    if report["format"] == lozo_sigma_batch.FORMAT:
        return lozo_sigma_batch.summary(report)
    if report["format"] == lozo_sweep.FORMAT:
        return lozo_sweep.summary(report)
    if report["format"] == lozo_lr.FORMAT:
        return lozo_lr.summary(report)
    initial = report["initial_validation"]
    groups = []
    for method, rates in report["rates"].items():
        for lr in rates:
            runs = [r for r in report["runs"] if r["method"] == method and r["lr"] == lr
                    and r["status"] == "completed"]
            if [r["seed"] for r in runs] != report["options"]["seeds"]:
                continue
            rows = [r["observations"][-1] for r in runs]
            vals = [row["validation"] for row in rows]
            scores = [v["top1"] for v in vals]
            groups.append(dict(method=method, lr=lr, top1=statistics.mean(scores),
                               loss=statistics.mean(v["loss"] for v in vals),
                               std=statistics.stdev(scores) if len(scores) > 1 else None,
                               deltas_pp=[100*(score-initial["top1"]) for score in scores]))
    return groups


def show(report):
    if report["format"] == lozo_guidance_report.FORMAT:
        return lozo_guidance_report.show(report)
    if report["format"] in lozo_momentum_report.PANELS:
        return lozo_momentum_report.show(report)
    if report["format"] == lozo_signal_report.FORMAT:
        return lozo_signal_report.show(report)
    if report["format"] == lozo_scope.FORMAT:
        return lozo_scope.show(report)
    if report["format"] in (lozo_followup.WIDE, lozo_followup.LENGTH):
        return lozo_followup.show(report)
    if report["format"] == lozo_sigma_batch.FORMAT:
        return lozo_sigma_batch.show(report)
    if report["format"] == lozo_sweep.FORMAT:
        return lozo_sweep.show(report)
    if report["format"] == lozo_lr.FORMAT:
        return lozo_lr.show(report)
    if report["format"] != FORMAT:
        raise ValueError("not a full-model ZO report")
    a = report["options"]
    total = len(a["seeds"])*sum(map(len, report["rates"].values()))
    done = sum(r["status"] == "completed" for r in report["runs"])
    print(f'{report["status"]} | 完成 {done}/{total} | 目标 {a["steps"]} 步 | 种子 {a["seeds"]}')
    if "initial_validation" not in report:
        return
    v = report["initial_validation"]
    print(f'训练前 | 验证 {v["samples"]} 张 | Top-1 {v["top1"]:.2%} | CE {v["loss"]:.6f}')
    for seed, train in report["initial_training_subset"].items():
        if train:
            print(f'{seed} 训练前 | 固定训练子集 {train["samples"]} 张 | '
                  f'Top-1 {train["top1"]:.2%} | CE {train["loss"]:.6f}')
    for run in report["runs"]:
        label = f'{run["seed"]} {run["method"]:<13} lr={run["lr"]:g}'
        for row in run["observations"]:
            v, t = row["validation"], row["training_subset"]
            fixed = f'固定子集 {t["top1"]:.2%} CE {t["loss"]:.6f} | ' if t else ""
            print(f'{label} | 第 {row["step"]} 步 | 查询 {row["queries"]} | {fixed}'
                  f'验证 Top-1 {v["top1"]:.2%} CE {v["loss"]:.6f} | '
                  f'GeLU 越界调用 {row["range_audit"]["gelu_out_of_range_calls"]}')
        if run["status"] != "completed":
            print(label, run["status"], run.get("attempted_step", 0), run.get("error", ""))
    for g in summary(report):
        spread = f' ± {g["std"]:.2%}' if g["std"] is not None else ""
        print(f'{g["method"]:<13} lr={g["lr"]:g} | 末步平均 Top-1 {g["top1"]:.2%}{spread} | '
              f'CE {g["loss"]:.6f} | 较训练前 {[round(d, 3) for d in g["deltas_pp"]]} pp')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    path = parser.parse_args().root / "report.json"
    if not path.exists():
        parser.error(f"no report yet at {path}")
    show(json.loads(path.read_text()))
