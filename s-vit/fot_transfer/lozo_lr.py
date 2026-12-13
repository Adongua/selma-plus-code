"""Paired LOZO learning-rate experiment. Status reporting needs only the standard library."""
import hashlib
import json
import math
from pathlib import Path
import statistics


FORMAT = "cifar10_lozo_lr_v1"
CASES = {
    "A": ("fixed", 1e-6),
    "B": ("fixed", 5e-7),
    "C": ("fixed", 3e-7),
    "D": ("cosine", 1e-6),
    "E": ("delayed-cosine", 1e-6),
}


def step_lr(config, step):
    """Use the absolute one-based update index, including after a restart."""
    base = config["lr"]
    if config.get("schedule", "fixed") == "fixed":
        return base
    start = max(1, config["decay_after"])
    if step <= start:
        return base
    # The zero endpoint is immediately after the last update, so all queries count.
    progress = (step-start) / (config["steps"]+1-start)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def load_control(a, hashes, expected_format):
    """Check the fixed-rate control and every fork point before starting any new run."""
    root = Path(a.lozo_baseline).resolve()
    raw = (root / "report.json").read_bytes()
    control = json.loads(raw)
    if (control["format"] != expected_format or control["status"] != "completed"
            or control["hashes"] != hashes):
        raise ValueError("LOZO control must be complete with matching data and weights")
    for key in ("seeds", "steps", "sigma", "lozo_rank", "step_interval", "batch_size",
                "train_eval_samples", "val_samples", "eval_batch_size", "eval_every_steps", "device"):
        if control["options"][key] != getattr(a, key):
            raise ValueError(f"LOZO control mismatch: {key}")
    expected = list(range(a.eval_every_steps, a.steps, a.eval_every_steps)) + [a.steps]
    runs = []
    for seed in a.seeds:
        cfg = dict(seed=seed, method="lozo", lr=CASES["A"][1], rank=a.lozo_rank,
                   sigma=a.sigma, interval=a.step_interval)
        matches = [r for r in control["runs"] if r["config"] == cfg and r["status"] == "completed"]
        if len(matches) != 1:
            raise ValueError(f"missing or duplicate fixed LOZO control for seed {seed}")
        rows = matches[0]["observations"]
        if ([r["step"] for r in rows] != expected or
                any(r["queries"] != 2*r["step"] or r["validation"]["samples"] != a.val_samples
                    for r in rows)):
            raise ValueError(f"incomplete LOZO control evaluations for seed {seed}")
        for row in rows:
            path = (root / row["checkpoint"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("control checkpoint outside baseline directory")
            row.update(checkpoint=str(path), from_baseline=True, step_lr=cfg["lr"])
            if row["step"] == a.decay_after:
                with path.open("rb") as saved:
                    if hashlib.file_digest(saved, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError(f"control checkpoint checksum mismatch for seed {seed}")
        for case, (schedule, lr) in CASES.items():
            config = dict(cfg, lr=lr, schedule=schedule, steps=a.steps,
                          decay_after=a.decay_after if case == "E" else 0)
            prefix = a.steps if case == "A" else a.decay_after if case == "E" else 0
            runs.append(dict(seed=seed, method="lozo", lr=lr, case=case, config=config,
                             inherited_steps=prefix, control_config=cfg,
                             status="completed" if case == "A" else "running",
                             observations=[r for r in rows if r["step"] <= prefix]))
    return control, hashlib.sha256(raw).hexdigest(), runs


def summary(report):
    """Compare common steps across matched seeds, never individual seed optima."""
    opts = report["options"]
    seeds = opts["seeds"]
    results = []
    for case in CASES:
        runs = [r for r in report["runs"] if r["case"] == case and r["status"] == "completed"]
        if [r["seed"] for r in runs] != seeds:
            if case == "A":
                raise ValueError("missing paired LOZO control")
            continue
        curve = []
        for rows in zip(*(r["observations"] for r in runs), strict=True):
            step = rows[0]["step"]
            if any(r["step"] != step or r["queries"] != 2*step for r in rows):
                raise ValueError("unpaired LOZO observations")
            scores = [r["validation"]["top1"] for r in rows]
            curve.append(dict(step=step, queries=2*step, step_lr=rows[0]["step_lr"],
                              scores=scores, top1=statistics.mean(scores),
                              std=statistics.stdev(scores) if len(scores) > 1 else None,
                              loss=statistics.mean(r["validation"]["loss"] for r in rows)))
        final = curve[-1]
        if final["step"] != opts["steps"]:
            raise ValueError("missing terminal LOZO observation")
        best = max(curve, key=lambda r: (r["top1"], -r["loss"], -r["step"]))
        pivot = next(r for r in curve if r["step"] == opts["decay_after"])
        if case == "A":
            control, early = final, pivot
        results.append(dict(case=case, curve=curve, best=best, final=final, pivot=pivot,
                            new_queries=sum(final["queries"] - 2*r["inherited_steps"] for r in runs),
                            change_pp=100*(final["top1"]-pivot["top1"]),
                            vs_early_control_pp=100*(final["top1"]-early["top1"]),
                            gelu_calls=[r["observations"][-1]["range_audit"]["gelu_out_of_range_calls"]
                                        for r in runs],
                            vs_control_pp=[100*(v-c) for v, c in zip(final["scores"], control["scores"])]))
    return results


def show(report):
    opts, runs = report["options"], report["runs"]
    done = sum(r["status"] == "completed" and r["case"] != "A" for r in runs)
    print(f'{report["status"]} | 新增训练完成 {done}/{(len(CASES)-1)*len(opts["seeds"])} | '
          f'种子 {opts["seeds"]} | A 复用已有对照 | E 接续第 {opts["decay_after"]} 步')
    for r in runs:
        if r["status"] != "completed" and ("attempted_step" in r or r.get("error")):
            last = r["observations"][-1]["step"] if r["observations"] else 0
            print(f'{r["case"]} {r["seed"]} {r["status"]} | 尝试步 {r.get("attempted_step")} '
                  f'| 已保存 {last}', r.get("error", ""))
    if "initial_validation" not in report:
        return
    initial = report["initial_validation"]
    print(f'训练前 | 验证 {initial["samples"]} 张 | Top-1 {initial["top1"]:.2%} | CE {initial["loss"]:.6f}')
    groups = summary(report)
    print('步数 | 训练查询 | ' + ' | '.join(f'{g["case"]} Top-1 / CE' for g in groups))
    for row in zip(*(g["curve"] for g in groups), strict=True):
        print(f'{row[0]["step"]:>5} | {row[0]["queries"]:>8} | ' +
              ' | '.join(f'{point["top1"]:.2%} / {point["loss"]:.6f}' for point in row))
    for group in groups:
        case, final, best = group["case"], group["final"], group["best"]
        name, lr = CASES[case]
        spread = f' ± {final["std"]:.2%}' if final["std"] is not None else ""
        print(f'{case} {name} {lr:g} | 第 {final["step"]} 步 {final["top1"]:.2%}{spread} '
              f'CE {final["loss"]:.6f} | 较 A {statistics.mean(group["vs_control_pp"]):+.2f} pp '
              f'{[round(d, 2) for d in group["vs_control_pp"]]} | '
              f'较本组第 {opts["decay_after"]} 步 {group["change_pp"]:+.2f} pp | '
              f'较 A 第 {opts["decay_after"]} 步 {group["vs_early_control_pp"]:+.2f} pp | '
              f'最高平均 {best["top1"]:.2%} @ {best["step"]} 步 ({best["queries"]} 次查询) | '
              f'GeLU 越界调用 {group["gelu_calls"]}')
