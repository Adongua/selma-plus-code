"""Two-stage LOZO validation at a common query budget. No torch needed for status."""
import hashlib
import json
import math
from pathlib import Path
import statistics

if __package__:
    from . import lozo_lr
else:
    import lozo_lr


FORMAT = "cifar10_lozo_rank_interval_v1"
RANKS = (1, 2, 4, 8, 16)
INTERVALS = (10, 50, 100, 200, 500)
CONTROL = (4, 100)


def new_run(opts, seed, rank, interval):
    # config.steps is the schedule horizon. options.steps is the stopping point.
    cfg = dict(method="lozo", seed=seed, lr=1e-6, sigma=opts["sigma"], rank=rank,
               interval=interval, schedule="cosine", decay_after=0, steps=opts["cosine_steps"])
    return dict(method="lozo", seed=seed, lr=cfg["lr"], case=f"r{rank}-v{interval}",
                config=cfg, observations=[], status="running")


def cosine_controls(opts, hashes, directory):
    """Import the recorded D observations, never its tuned weights as an initial model."""
    root = Path(directory).resolve()
    raw = (root / "report.json").read_bytes()
    source = json.loads(raw)
    if (source["format"] != lozo_lr.FORMAT or source["status"] != "completed"
            or source["hashes"] != hashes or source["options"]["steps"] != opts["cosine_steps"]):
        raise ValueError("need a completed LOZO LR report with matching data, weights and cosine horizon")
    for key in ("seeds", "batch_size", "sigma", "lozo_rank", "step_interval", "device",
                "eval_every_steps", "eval_batch_size", "train_eval_samples", "val_samples"):
        if source["options"][key] != opts[key]:
            raise ValueError(f"LOZO D control mismatch: {key}")
    expected = list(range(opts["eval_every_steps"], opts["steps"]+1, opts["eval_every_steps"]))
    runs = []
    for seed in opts["seeds"]:
        baseline = new_run(opts, seed, *CONTROL)
        matched = [r for r in source["runs"] if r["case"] == "D" and r["seed"] == seed
                   and r["status"] == "completed" and r["config"] == baseline["config"]]
        if len(matched) != 1:
            raise ValueError(f"expected one completed cosine D control for seed {seed}")
        rows = [dict(r) for r in matched[0]["observations"] if r["step"] <= opts["steps"]]
        if [row["step"] for row in rows] != expected:
            raise ValueError(f"missing D observations for seed {seed}")
        for row in rows:
            path = (root / row["checkpoint"]).resolve()
            step = row["step"]
            if (not path.is_relative_to(root) or row["queries"] != 2*step
                    or row["validation"]["samples"] != opts["val_samples"]
                    or not math.isclose(row["step_lr"], lozo_lr.step_lr(baseline["config"], step),
                                        rel_tol=1e-12)):
                raise ValueError(f"incompatible D observation for seed {seed} step {step}")
            row["checkpoint"] = str(path)
        baseline.update(observations=rows, status="completed", source_case="D")
        runs.append(baseline)
    return source, hashlib.sha256(raw).hexdigest(), runs


def load_control(opts, hashes):
    source, digest, controls = cosine_controls(opts, hashes, opts["lozo_sweep_from"])
    runs = [baseline if rank == CONTROL[0] else new_run(opts, baseline["seed"], rank, CONTROL[1])
            for baseline in controls for rank in RANKS]
    return source, digest, runs


def aggregate(report, rank, interval):
    runs = [r for r in report["runs"] if (r["config"]["rank"], r["config"]["interval"]) == (rank, interval)]
    group = aggregate_runs(report["options"], runs)
    if group is not None:
        group.update(rank=rank, interval=interval)
    return group


def aggregate_runs(opts, runs):
    """Use the same step and the same ordered seeds, including for the borrowed control."""
    if any(r["status"] != "completed" for r in runs) or [r["seed"] for r in runs] != opts["seeds"]:
        return None
    curve = []
    for rows in zip(*(r["observations"] for r in runs), strict=True):
        step = rows[0]["step"]
        samples = rows[0]["cumulative"]["samples"]
        if any(row["step"] != step or row["queries"] != 2*step
               or row["cumulative"]["samples"] != samples
               or row["validation"]["samples"] != opts["val_samples"] for row in rows):
            raise ValueError("unpaired LOZO evaluation")
        vals = [row["validation"] for row in rows]
        scores = [v["top1"] for v in vals]
        correct = sum(v["correct"] for v in vals)
        curve.append(dict(step=step, queries=2*step, samples=samples, scores=scores, summed_correct=correct,
                          top1=correct/(len(vals)*opts["val_samples"]),
                          std=statistics.stdev(scores) if len(scores) > 1 else None,
                          loss=statistics.mean(v["loss"] for v in vals)))
    if not curve or curve[-1]["step"] != opts["steps"]:
        raise ValueError("missing LOZO terminal observation")
    last = [r["observations"][-1] for r in runs]
    return dict(curve=curve, final=curve[-1],
                gelu_calls=[row["range_audit"]["gelu_out_of_range_calls"] for row in last],
                max_abs_c=max(row["cumulative"]["max_abs_c"] for row in last),
                mean_abs_delta=statistics.mean(row["cumulative"]["abs_delta_sum"]/opts["steps"]
                                               for row in last))


def winner(groups):
    # With identical validation sizes and seeds, maximize mean accuracy, then minimize CE.
    return min(groups, key=lambda g: (-g["final"]["summed_correct"], g["final"]["loss"],
                                      g["rank"], -g["interval"]))


def summary(report):
    ctrl = aggregate(report, *CONTROL)
    if ctrl is None:
        raise ValueError("missing LOZO D control")
    ranks = [g for r in RANKS if (g := aggregate(report, r, CONTROL[1])) is not None]
    result = dict(ranks=ranks, intervals=[], selected_rank=None, selected_interval=None)
    for group in ranks:
        compare(group, ctrl, ctrl)
    if len(ranks) == len(RANKS):
        best = winner(ranks)
        rank = result["selected_rank"] = best["rank"]
        for v in INTERVALS:
            group = aggregate(report, rank, v)
            if group is not None:
                compare(group, best, ctrl)
                result["intervals"].append(group)
        if len(result["intervals"]) == len(INTERVALS):
            result["selected_interval"] = winner(result["intervals"])["interval"]
    return result


def compare(group, control, original):
    final = group["final"]
    group["paired_pp"] = [100*(a-b) for a, b in zip(final["scores"], control["final"]["scores"])]
    group["vs_d_pp"] = 100*(final["top1"] - original["final"]["top1"])


def training_seeds(report):
    """Advance only after every rank has completed. A resumed second stage stays locked."""
    opts = report["options"]
    if "selected_rank" not in report:
        yield from opts["seeds"]
        rank = summary(report)["selected_rank"]
        if rank is None:
            return
        report["selected_rank"] = rank
        for seed in opts["seeds"]:
            for v in INTERVALS:
                if v != CONTROL[1]:
                    report["runs"].append(new_run(opts, seed, rank, v))
        print(json.dumps(dict(event="rank_selected", rank=rank, intervals=INTERVALS)), flush=True)
    elif summary(report)["selected_rank"] != report["selected_rank"]:
        raise ValueError("rank selection changed on resume")
    yield from opts["seeds"]


def show(report):
    opts = report["options"]
    extra = [r for r in report["runs"] if not r.get("source_case")]
    done = sum(r["status"] == "completed" for r in extra)
    total = len(opts["seeds"])*(len(RANKS)+len(INTERVALS)-2)
    print(f'{report["status"]} | 新增完成 {done}/{total} | 种子 {opts["seeds"]} | '
          f'第 {opts["steps"]} 步 | 训练查询 {2*opts["steps"]} | 余弦周期 {opts["cosine_steps"]}')
    for run in extra:
        if run["status"] != "completed" and "attempted_step" in run:
            rows = run["observations"]
            print(run["case"], run["seed"], run["status"], "进度", run["attempted_step"],
                  "已保存", rows[-1]["step"] if rows else 0, run.get("error", ""))
    initial = report["initial_validation"]
    print(f'训练前 | 验证 {initial["samples"]} 张 | Top-1 {initial["top1"]:.2%} | CE {initial["loss"]:.6f}')
    result = summary(report)
    for label, key in (("秩对照，固定 v=100", "ranks"), ("刷新间隔对照，固定选中秩", "intervals")):
        groups = result[key]
        if not groups or (key == "intervals" and "selected_rank" not in report):
            continue
        print(label, "| 配对变化均相对本阶段对照，单位为百分点")
        for g in groups:
            f = g["final"]
            spread = f' ± {f["std"]:.2%}' if f["std"] is not None else ""
            print(f'r={g["rank"]:>2} v={g["interval"]:>3} | Top-1 {f["top1"]:.2%}{spread} '
                  f'| CE {f["loss"]:.6f} | 较 D {g["vs_d_pp"]:+.2f} pp '
                  f'| 配对 {[round(d,2) for d in g["paired_pp"]]} | GeLU 越界 {g["gelu_calls"]}')
    if result["selected_rank"] is not None:
        print("选中秩", result["selected_rank"])
    if result["selected_interval"] is not None:
        print("选中刷新间隔", result["selected_interval"])
        best = winner(result["intervals"])
        print(f'最终候选 r={best["rank"]} v={best["interval"]} | Top-1 {best["final"]["top1"]:.2%} '
              f'| 较训练前 {100*(best["final"]["top1"] - initial["top1"]):+.2f} pp '
              f'| 较 D {best["vs_d_pp"]:+.2f} pp')
