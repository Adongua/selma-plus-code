"""Compare low-rank momentum or guided probes against a matched full LOZO control."""
import math
import statistics

if __package__:
    from . import lozo_followup, lozo_guidance_report, lozo_sigma_batch, lozo_sweep
else:
    import lozo_followup
    import lozo_guidance_report
    import lozo_sigma_batch
    import lozo_sweep


FORMAT = "cifar10_lozo_momentum_v1"
GUIDED_FORMAT = "cifar10_lozo_guided_v1"
CASES = ("full", "momentum", "nesterov")
PANELS = {FORMAT: CASES, GUIDED_FORMAT: ("full", "guided")}
BETA = .9


def load_control(opts, hashes, fmt=FORMAT):
    key = "lozo_guided_from" if fmt == GUIDED_FORMAT else "lozo_momentum_from"
    root, source, digest = lozo_followup.read_source(
        opts[key], lozo_sigma_batch.FORMAT, opts, hashes)
    if any(opts[k] != source["options"][k] for k in ("steps", "cosine_steps")):
        raise ValueError("momentum comparison must match the reference step and cosine horizon")
    runs = []
    for base in lozo_followup.prefix_runs(root, source, opts["sigma"]):
        base["case"] = "full"
        runs.append(base)
        for case in PANELS[fmt][1:]:
            run = lozo_sigma_batch.new_run(opts, base["seed"], opts["sigma"], opts["batch_size"])
            run["case"] = case
            run["config"].update(optimizer=case, beta=BETA, reset_on_refresh=True)
            if case == "guided":
                run["config"].update(alpha=lozo_guidance_report.ALPHA, history="mixed_factor",
                                     normalization="global_lifted_l2", weight_update="lozo")
            runs.append(run)
    return source, digest, runs


def summary(report):
    opts = report["options"]
    cases = PANELS[report["format"]]
    groups = []
    expected = list(range(opts["eval_every_steps"], opts["steps"]+1, opts["eval_every_steps"]))
    for case in cases:
        runs = [r for r in report["runs"] if r["case"] == case]
        g = lozo_sweep.aggregate_runs(opts, runs)
        if g is None:
            if case == "full":
                raise ValueError("missing paired LOZO control")
            continue
        if ([p["step"] for p in g["curve"]] != expected or
                any(p["samples"] != opts["batch_size"]*p["step"] for p in g["curve"])):
            raise ValueError("unmatched LOZO momentum evaluation or sample budget")
        last = [r["observations"][-1] for r in runs]
        ref = groups[0]["final"] if groups else g["final"]
        g.update(case=case, gain_pp=100*(g["final"]["top1"]-report["initial_validation"]["top1"]),
                 paired_pp=[100*(a-b) for a, b in zip(g["final"]["scores"], ref["scores"], strict=True)],
                 displacement_l2=statistics.mean(math.hypot(*row["parameter_delta_l2"].values())
                                                 for row in last),
                 train_ce=(statistics.mean(row["training_subset"]["loss"] for row in last)
                           if opts["train_eval_samples"] else None),
                 gelu_max_abs=max(row["range_audit"]["gelu_max_abs"] for row in last))
        if case != "full":
            stats = [row["cumulative"] for row in last]
            actual = statistics.mean(s["update_l2_sum"] for s in stats)
            raw = statistics.mean(s["raw_update_l2_sum"] for s in stats)
            g.update(mean_update_l2=actual/opts["steps"], mean_raw_update_l2=raw/opts["steps"],
                     path_ratio=actual/raw if raw else None,
                     max_update_l2=max(s["max_update_l2"] for s in stats))
            if case == "guided":
                controls = [r for r in report["runs"] if r["case"] == "full"]
                g["paired_ce"] = [row["validation"]["loss"]-r["observations"][-1]["validation"]["loss"]
                                  for row, r in zip(last, controls, strict=True)]
                g["guided_steps"] = [s["guided_steps"] for s in stats]
                max_guided = opts["steps"]-1-opts["steps"]//opts["step_interval"]
                if any(not 0 <= n <= max_guided for n in g["guided_steps"]):
                    raise ValueError("invalid count of guided steps")
        groups.append(g)
    winner = min(groups, key=lambda item: (-item["final"]["summed_correct"], item["final"]["loss"]))
    return dict(groups=groups, selected_case=winner["case"] if len(groups) == len(cases) else None)


def show(report):
    extra = [r for r in report["runs"] if not r.get("source_case")]
    done = sum(r["status"] == "completed" for r in extra)
    initial = report["initial_validation"]
    print(f'{report["status"]} | 新增完成 {done}/{len(extra)} | 种子 {report["options"]["seeds"]} | '
          f'复用 full | 训练前 {initial["top1"]:.2%} CE {initial["loss"]:.6f} | 验证 {initial["samples"]} 张')
    config = extra[0]["config"]
    alpha = f'α={config["alpha"]} | ' if "alpha" in config else ""
    print(f'{alpha}β={config["beta"]} | 动量元素 {report["momentum_elements"]:,} | '
          f'全模型参数 {report["trainable_parameters"]:,} | 基底刷新时重置动量')
    for r in extra:
        if r["case"] == "guided" and r["observations"]:
            last = r["observations"][-1]
            val = last["validation"]
            print(f'  {r["seed"]} guided | 已保存 {last["step"]} 步 | 查询 {last["queries"]} | '
                  f'验证 Top-1 {val["top1"]:.2%} CE {val["loss"]:.6f} | '
                  f'引导 {last["cumulative"]["guided_steps"]} 步')
        if r["status"] != "completed" and "attempted_step" in r:
            saved = r["observations"][-1]["step"] if r["observations"] else 0
            print(r["case"], r["seed"], r["status"], "进度", r["attempted_step"],
                  "已保存", saved, r.get("error", ""))
    result = summary(report)
    for g in result["groups"]:
        f = g["final"]
        spread = f' ± {f["std"]:.2%}' if f["std"] is not None else ""
        print(f'{g["case"]:<9} | {f["step"]} 步 | 查询 {f["queries"]} | '
              f'验证 Top-1 {f["top1"]:.2%}{spread} CE {f["loss"]:.6f} | 较训练前 {g["gain_pp"]:+.2f} pp | '
              f'较 full {statistics.mean(g["paired_pp"]):+.2f} pp {[round(d, 2) for d in g["paired_pp"]]}')
        train = f'固定子集 CE {g["train_ce"]:.6f} | ' if g["train_ce"] is not None else ""
        print(f'  {train}净位移 L2 {g["displacement_l2"]:.6g} | 平均 |Δ| {g["mean_abs_delta"]:.6g} | '
              f'最大 |c| {g["max_abs_c"]:.6g} | GeLU 越界 {g["gelu_calls"]} 最大 {g["gelu_max_abs"]:.4f}')
        if g["case"] == "guided":
            print(f'  引导步数 {g["guided_steps"]} | 每步更新 L2 均值 {g["mean_update_l2"]:.6g} '
                  f'最大 {g["max_update_l2"]:.6g} | 较 full 的 CE 变化 {[round(v, 6) for v in g["paired_ce"]]}')
        elif g["case"] != "full":
            ratio = f'{g["path_ratio"]:.2%}' if g["path_ratio"] is not None else "N/A"
            print(f'  每步实际更新 L2 均值 {g["mean_update_l2"]:.6g} 最大 {g["max_update_l2"]:.6g} | '
                  f'同位置未平滑 L2 均值 {g["mean_raw_update_l2"]:.6g} | 累计长度比 {ratio}')
        print("  验证曲线 " + "  ".join(f'{p["step"]} {p["top1"]:.2%}/{p["loss"]:.6f}' for p in g["curve"]))
    if result["selected_case"]:
        print("末步平均验证 Top-1 选中", result["selected_case"])
