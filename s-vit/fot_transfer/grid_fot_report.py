"""Read the validation results of a grid FoT panel, including partial runs."""
import argparse
import json
import statistics
from pathlib import Path


ARMS = (("random", 4), ("grid", 4), ("random", 16), ("grid", 16))
FORMAT = "cifar10_grid_fot_v1"


def summarize(report):
    """Compare fixed endpoints only. Never substitute a best or shorter run."""
    seeds = report["options"]["seeds"]
    initial = report["initial_validation"]["top1"]
    ends = {(run["seed"], run["name"]): run["observations"][-1]["validation"]
            for run in report["runs"] if run["status"] == "completed"}
    summary = []
    for kind, rank in ARMS:
        name = f"{kind}-r{rank}"
        if any((s, name) not in ends for s in seeds):
            continue
        acc = [ends[s, name]["top1"] for s in seeds]
        row = dict(method=name, seeds=len(seeds), mean_top1=statistics.mean(acc),
                   std_top1=statistics.stdev(acc) if len(acc) > 1 else None,
                   mean_loss=statistics.mean(ends[s, name]["loss"] for s in seeds),
                   vs_no_prompt_pp=100*(statistics.mean(acc)-initial))
        for key, baseline in (("original", "random-r4"), ("same_rank", f"random-r{rank}")):
            if all((s, baseline) in ends for s in seeds):
                diffs = [100*(ends[s, name]["top1"]-ends[s, baseline]["top1"]) for s in seeds]
                row[f"vs_{key}_pp"] = statistics.mean(diffs)
                row[f"vs_{key}_paired_pp"] = diffs
        summary.append(row)
    return summary


def show(report):
    if report["format"] != FORMAT:
        raise ValueError("expected a CIFAR-10 grid FoT report")
    opts = report["options"]
    total = len(opts["seeds"]) * len(ARMS)
    done = sum(run["status"] == "completed" for run in report["runs"])
    print(f'状态 {report["status"]} | 完成 {done}/{total} | 种子顺序 {opts["seeds"]}')
    if "initial_validation" not in report:
        print("正在准备无提示基线")
        return
    ref = report["initial_validation"]
    print(f'无提示 | 验证样本 {ref["samples"]} | Top-1 {ref["top1"]:.2%} | CE {ref["loss"]:.6f}')
    for run in report["runs"]:
        label = f'{run["seed"]} {run["name"]:<10}'
        if run["observations"]:
            row = run["observations"][-1]
            val = row["validation"]
            print(f'{label} | 步数 {row["step"]} | 训练查询 {row["queries"]} | '
                  f'Top-1 {val["top1"]:.2%} | CE {val["loss"]:.6f} | '
                  f'对→错 {val["correct_to_wrong"]} | 错→对 {val["wrong_to_correct"]} | '
                  f'GeLU 越界调用 {row["range_audit"]["gelu_out_of_range_calls"]}')
        if run["status"] == "running":
            print(f'{label} | 最近记录到第 {run.get("attempted_step", 0)} 步')
        elif run["status"] == "range_failure":
            print(f'{label} | 第 {run["attempted_step"]} 步越界 | {run["error"]}')
    rows = summarize(report)
    if not rows:
        return
    print(f'第 {opts["steps"]} 步 | 完成全部种子的组别 | 变化单位为百分点')
    for row in rows:
        sd = row["std_top1"]
        spread = f" ± {sd:.2%}" if sd is not None else ""
        parts = [f'{row["method"]:<10}', f'Top-1 {row["mean_top1"]:.2%}{spread}',
                 f'CE {row["mean_loss"]:.6f}', f'相对无提示 {row["vs_no_prompt_pp"]:+.2f}']
        if "vs_original_pp" in row:
            parts.append(f'相对原 FoT {row["vs_original_pp"]:+.2f}')
        if row["method"].startswith("grid") and "vs_same_rank_paired_pp" in row:
            paired = ", ".join(f"{v:+.2f}" for v in row["vs_same_rank_paired_pp"])
            parts.append(f'相对同维随机基底 {row["vs_same_rank_pp"]:+.2f} [{paired}]')
        print(" | ".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output / "report.json"
    if not path.exists():
        parser.error(f"尚无报告 {path}")
    show(json.loads(path.read_text()))
