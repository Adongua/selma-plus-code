"""Paired LOZO perturbation and duration studies, including stdlib-only status."""
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import lozo_lr, lozo_sigma_batch, lozo_sweep
else:
    import lozo_lr
    import lozo_sigma_batch
    import lozo_sweep


WIDE = "cifar10_lozo_sigma_wide_v1"
LENGTH = "cifar10_lozo_length_v1"
SIGMAS = (.002, .003, .005, .008, .010)
EPOCHS = (1, 2, 3)


def read_source(directory, fmt, opts, hashes):
    root = Path(directory).resolve()
    raw = (root / "report.json").read_bytes()
    source = json.loads(raw)
    if (source["format"] != fmt or source["hashes"] != hashes
            or source["status"] not in ("completed", "range_failure")
            or any(r["status"] not in ("completed", "range_failure") for r in source["runs"])):
        raise ValueError("need a finished LOZO study with matching inputs")
    for key in ("seeds", "methods", "lozo_rank", "step_interval", "batch_size", "device",
                "eval_every_steps", "eval_batch_size", "train_eval_samples", "val_samples"):
        if opts[key] != source["options"][key]:
            raise ValueError(f"LOZO study mismatch: {key}")
    return root, source, hashlib.sha256(raw).hexdigest()


def prefix_runs(root, source, sigma):
    """Import the paired short trajectory, retaining exact checkpoint provenance."""
    opts = source["options"]
    expected = list(range(opts["eval_every_steps"], opts["steps"]+1, opts["eval_every_steps"]))
    for seed in opts["seeds"]:
        base = lozo_sigma_batch.new_run(opts, seed, sigma, 4)
        matches = [r for r in source["runs"] if r["case"] == base["case"] and r["seed"] == seed]
        if len(matches) != 1 or matches[0]["status"] != "completed" or matches[0]["config"] != base["config"]:
            raise ValueError(f"missing or incompatible LOZO reference for seed {seed}")
        directory = root
        if source["format"] == WIDE and sigma == SIGMAS[0]:
            # This trajectory belongs to the original sigma/batch study.
            directory = Path(opts["lozo_sigma_wide_from"]).resolve()
        rows = [dict(row) for row in matches[0]["observations"]]
        if [row["step"] for row in rows] != expected or not rows or rows[-1]["step"] != opts["steps"]:
            raise ValueError(f"incomplete LOZO reference for seed {seed}")
        for row in rows:
            step, val = row["step"], row["validation"]
            path = (directory / row["checkpoint"]).resolve()
            if (not path.is_relative_to(directory) or row["queries"] != 2*step
                    or row["cumulative"]["samples"] != step*4 or val["samples"] != opts["val_samples"]
                    or not math.isclose(val["top1"], val["correct"]/val["samples"])
                    or not math.isfinite(val["loss"])
                    or not math.isclose(row["step_lr"], lozo_lr.step_lr(base["config"], step), rel_tol=1e-12)):
                raise ValueError(f"incompatible LOZO reference at seed {seed} step {step}")
            row["checkpoint"] = str(path)
        base.update(status="completed", observations=rows, source_case=base["case"])
        yield base


def wide_runs(opts, hashes):
    root, source, digest = read_source(opts["lozo_sigma_wide_from"], lozo_sigma_batch.FORMAT, opts, hashes)
    if any(opts[k] != source["options"][k] for k in ("steps", "cosine_steps")):
        raise ValueError("LOZO stopping point or cosine horizon changed")
    runs = []
    for base in prefix_runs(root, source, SIGMAS[0]):
        runs.append(base)
        runs.extend(lozo_sigma_batch.new_run(opts, base["seed"], s, 4) for s in SIGMAS[1:])
    return source, digest, runs


def length_runs(opts, hashes, epoch_steps):
    root, source, digest = read_source(opts["lozo_length_from"], WIDE, opts, hashes)
    if opts["steps"] != max(EPOCHS)*epoch_steps or source["options"]["cosine_steps"] != epoch_steps:
        raise ValueError("expected three epochs and a one-epoch cosine horizon in the sigma study")
    sigma = summary(source)["selected_sigma"]
    if sigma is None or sigma != source["summary"]["selected_sigma"]:
        raise ValueError("inconsistent sigma selection")
    opts.update(sigma=sigma, epoch_steps=epoch_steps, prefix_steps=source["options"]["steps"])
    runs = []
    for base in prefix_runs(root, source, sigma):
        # Only the one-epoch schedule is identical to the short run through the fork point.
        last = base["observations"][-1]
        with Path(last["checkpoint"]).open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() != last["sha256"]:
                raise ValueError(f"prefix checkpoint checksum mismatch for seed {base['seed']}")
        base.update(case="prefix", target_step=opts["prefix_steps"])
        runs.append(base)
        for epochs in EPOCHS:
            target = epochs*epoch_steps
            run = lozo_sigma_batch.new_run(dict(opts, cosine_steps=target), base["seed"], sigma, 4)
            run.update(case=f"epoch-{epochs}", target_step=target,
                       observations=list(base["observations"]) if epochs == 1 else [])
            runs.append(run)
    return source, digest, runs


def summary(report):
    opts = report["options"]
    wide = report["format"] == WIDE
    labels = ([lozo_sigma_batch.case(s, 4) for s in SIGMAS] if wide else
              ["prefix"] + [f"epoch-{e}" for e in EPOCHS])
    groups = []
    for label in labels:
        runs = [r for r in report["runs"] if r["case"] == label]
        target = runs[0].get("target_step", opts["steps"]) if runs else opts["steps"]
        g = lozo_sweep.aggregate_runs(dict(opts, steps=target), runs)
        if g is None:
            if label == labels[0]:
                raise ValueError("missing paired LOZO reference")
            continue
        rows = [r["observations"][-1] for r in runs]
        g.update(case=label, sigma=runs[0]["config"]["sigma"], target_step=target,
                 max_abs_lr_c=max(row["max_abs_lr_c"] for row in rows),
                 abs_c_above_8=[row["cumulative"]["abs_c_above_8"] for row in rows],
                 gelu_max_abs=max(row["range_audit"]["gelu_max_abs"] for row in rows))
        groups.append(g)
        g["paired_pp"] = [100*(x-y) for x, y in zip(g["final"]["scores"], groups[0]["final"]["scores"])]
    # A failed seed excludes its whole configuration. Never choose from a live panel.
    finished = all(r["status"] in ("completed", "range_failure") for r in report["runs"])
    key = "sigma" if wide else "target_step"
    winner = lozo_sigma_batch.select(groups, "final", key) if finished else None
    return {"groups": groups, "selected_" + key: winner}


def show(report):
    opts = report["options"]
    extra = [r for r in report["runs"] if not r.get("source_case")]
    done = sum(r["status"] == "completed" for r in extra)
    print(f'{report["status"]} | 新增完成 {done}/{len(extra)} | 种子 {opts["seeds"]} | '
          f'BS=4 | r=4 | v=100 | 对照 {opts.get("prefix_steps", opts["steps"])} 步')
    for run in extra:
        if run["status"] != "completed" and "attempted_step" in run:
            saved = run["observations"][-1]["step"] if run["observations"] else 0
            print(run["case"], run["seed"], run["status"], "进度", run["attempted_step"],
                  "已保存", saved, run.get("error", ""))
    initial = report["initial_validation"]
    print(f'训练前 | 验证 {initial["samples"]} 张 | Top-1 {initial["top1"]:.2%} | CE {initial["loss"]:.6f}')
    result = summary(report)
    for g in result["groups"]:
        f = g["final"]
        spread = f' ± {f["std"]:.2%}' if f["std"] is not None else ""
        print(f'σ={g["sigma"]:g} | {f["step"]} 步 | 查询 {f["queries"]} | 样本 {f["samples"]} | '
              f'Top-1 {f["top1"]:.2%}{spread} | CE {f["loss"]:.6f} | '
              f'较训练前 {100*(f["top1"]-initial["top1"]):+.2f} pp | '
              f'较对照 {[round(d, 2) for d in g["paired_pp"]]} pp')
        print(f'  平均 |Δ| {g["mean_abs_delta"]:.6g} | 最大 |c| {g["max_abs_c"]:.6g} | '
              f'最大 |lr·c| {g["max_abs_lr_c"]:.6g} | |c|>8 次数 {g["abs_c_above_8"]} | '
              f'GeLU 越界调用 {g["gelu_calls"]} | 最大绝对值 {g["gelu_max_abs"]:.5f}')
        print("  验证曲线（步数 Top-1/CE） " +
              "  ".join(f'{p["step"]} {p["top1"]:.2%}/{p["loss"]:.6f}' for p in g["curve"]))
    if result.get("selected_sigma") is not None:
        print("选中 σ", result["selected_sigma"])
    if result.get("selected_target_step") is not None:
        print("选中训练步数", result["selected_target_step"])
