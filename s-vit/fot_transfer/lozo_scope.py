"""Paired, two-query LOZO comparisons of parameter scope and prefix reuse."""
import statistics

if __package__:
    from . import lozo_followup, lozo_sigma_batch, lozo_sweep
else:
    import lozo_followup
    import lozo_sigma_batch
    import lozo_sweep


FORMAT = "cifar10_lozo_scope_v1"
CASES = ("full", "head", "last1", "last3", "middle3", "affine3", "cycle3")


def phases(case, depth, params):
    """Each phase specifies exactly which weights can change in that step."""
    if depth != 9 or case not in CASES:
        raise ValueError("expected nine transformer blocks and a known scope")
    sizes = {k: p.numel() for k, p in params.items()}

    def phase(start, keys):
        keys = list(keys)
        if not keys:
            raise ValueError(f"empty scope {case}")
        return dict(start=start, keys=keys, parameters=sum(sizes[k] for k in keys),
                    block_calls=2*depth-start)

    if case == "full":
        return [phase(0, sizes)]  # imported reference, both full forwards
    head = [k for k in sizes if k.startswith("head.")]
    readout = [k for k in sizes if k.startswith(("norm.", "head."))]
    if case == "head":
        return [phase(depth, head)]
    if case == "cycle3":
        # A four-step cycle is coprime with the three-party data rotation.
        groups = [phase(i, (k for k in sizes if k.startswith(f"b{i}."))) for i in range(6, 9)]
        return groups + [phase(depth, readout)]
    first = {"middle3": 3, "last1": 8}.get(case, 6)
    stop = 6 if case == "middle3" else 9
    prefixes = tuple(f"b{i}." for i in range(first, stop))
    block = [k for k in sizes if k.startswith(prefixes)]
    if case == "affine3":
        block = [k for k in block if k.endswith((".bias", ".pre.weight", ".norm.weight"))]
    return [phase(first, block + readout)]


def load_control(opts, hashes, spec, params):
    root, source, digest = lozo_followup.read_source(
        opts["lozo_scope_from"], lozo_sigma_batch.FORMAT, opts, hashes)
    if any(opts[k] != source["options"][k] for k in ("steps", "cosine_steps")):
        raise ValueError("scope comparison must match the reference step and cosine horizon")
    runs = []
    for base in lozo_followup.prefix_runs(root, source, opts["sigma"]):
        for case in CASES:
            if case == "full":
                run = base
            else:
                run = lozo_sigma_batch.new_run(opts, base["seed"], opts["sigma"], 4)
                run["config"]["scope"] = case
            schedule = phases(case, len(spec["blocks"]), params)
            names = set().union(*(p["keys"] for p in schedule))
            run.update(case=case, phases=schedule,
                       trainable_parameters=sum(params[k].numel() for k in names))
            runs.append(run)
    return source, digest, runs


def summary(report):
    opts = report["options"]
    groups = []
    for case in CASES:
        runs = [r for r in report["runs"] if r["case"] == case]
        g = lozo_sweep.aggregate_runs(opts, runs)
        if g is None:
            if case == "full":
                raise ValueError("missing paired full-model LOZO control")
            continue
        steps = opts["steps"]
        schedule = runs[0]["phases"]
        counts = [len(range(i, steps, len(schedule))) for i in range(len(schedule))]
        total = sum(n*p["block_calls"] for n, p in zip(counts, schedule))
        if case != "full":
            for run in runs:
                if run["phases"] != schedule:
                    raise ValueError("scope differs between paired seeds")
                for row in run["observations"]:
                    budget = row["cumulative"]
                    if (budget["samples"] != 4*row["step"] or
                            budget["train_blocks"] != sum(
                                len(range(i, row["step"], len(schedule)))*p["block_calls"]
                                for i, p in enumerate(schedule))):
                        raise ValueError("unexpected training sample or block budget")
        ref = groups[0] if groups else g
        last = [r["observations"][-1] for r in runs]
        g.update(case=case, trainable_parameters=runs[0]["trainable_parameters"],
                 phase_updates=counts, train_blocks=total, blocks_per_step=total/steps,
                 mean_active=sum(n*p["parameters"] for n, p in zip(counts, schedule))/steps,
                 paired_pp=[100*(a-b) for a,b in zip(g["final"]["scores"], ref["final"]["scores"])],
                 train_ce=(statistics.mean(row["training_subset"]["loss"] for row in last)
                           if opts["train_eval_samples"] else None),
                 gelu_max_abs=max(row["range_audit"]["gelu_max_abs"] for row in last))
        groups.append(g)
    complete = len(groups) == len(CASES)
    winner = min(groups, key=lambda g: (-g["final"]["summed_correct"], g["final"]["loss"], g["train_blocks"]))
    return dict(groups=groups, selected_scope=winner["case"] if complete else None)


def show(report):
    extra = [r for r in report["runs"] if not r.get("source_case")]
    done = sum(r["status"] == "completed" for r in extra)
    initial = report["initial_validation"]
    print(f'{report["status"]} | 新增完成 {done}/{len(extra)} | 种子 {report["options"]["seeds"]} | '
          f'训练前 {initial["top1"]:.2%} CE {initial["loss"]:.6f} | 验证 {initial["samples"]} 张')
    for r in extra:
        if r["status"] != "completed" and "attempted_step" in r:
            saved = r["observations"][-1]["step"] if r["observations"] else 0
            print(r["case"], r["seed"], r["status"], "进度", r["attempted_step"],
                  "已保存", saved, r.get("error", ""))
    result = summary(report)
    for g in result["groups"]:
        f = g["final"]
        spread = f' ± {f["std"]:.2%}' if f["std"] is not None else ""
        train = f'固定子集 CE {g["train_ce"]:.6f} | ' if g["train_ce"] is not None else ""
        print(f'{g["case"]:<8} | {f["step"]} 步 | 查询 {f["queries"]} | '
              f'验证 Top-1 {f["top1"]:.2%}{spread} CE {f["loss"]:.6f} | {train}'
              f'较 full {[round(d, 2) for d in g["paired_pp"]]} pp')
        print(f'  参数 {g["trainable_parameters"]:,} | 每步平均更新 {g["mean_active"]:,.1f} | '
              f'每步 Block {g["blocks_per_step"]:g} | 平均 |Δ| {g["mean_abs_delta"]:.6g} | '
              f'最大 |c| {g["max_abs_c"]:.6g} | GeLU 越界 {g["gelu_calls"]} 最大 {g["gelu_max_abs"]:.4f}')
        print("  验证曲线 " + "  ".join(f'{p["step"]} {p["top1"]:.2%}/{p["loss"]:.6f}' for p in g["curve"]))
    if result["selected_scope"]:
        print("末步平均验证 Top-1 选中", result["selected_scope"])
