"""Paired LOZO sigma and batch-size comparisons with a shared D control."""
if __package__:
    from . import lozo_sweep
else:
    import lozo_sweep


FORMAT = "cifar10_lozo_sigma_batch_v1"
SIGMAS = (0.0005, 0.001, 0.002)
BATCHES = (4, 8, 16, 32, 64)
CONTROL = (0.001, 4)


def case(sigma, batch):
    return f"s{sigma:g}-b{batch}"


def matched_step(opts, batch):
    # A complete round consumes the same shuffled prefix at each of the three parties.
    target = opts["steps"] * opts["batch_size"]
    if target % (3 * batch) == 0:
        return target // batch
    return None


def new_run(opts, seed, sigma, batch):
    run = lozo_sweep.new_run(opts, seed, *lozo_sweep.CONTROL)
    run["config"].update(sigma=sigma, batch_size=batch)
    run.update(case=case(sigma, batch), sample_step=matched_step(opts, batch))
    return run


def load_control(opts, hashes):
    source, digest, controls = lozo_sweep.cosine_controls(opts, hashes, opts["lozo_sigma_batch_from"])
    runs = []
    for baseline in controls:
        if any(row["cumulative"]["samples"] != row["step"] * CONTROL[1]
               for row in baseline["observations"]):
            raise ValueError("unexpected D training sample budget")
        baseline.update(case=case(*CONTROL), sample_step=matched_step(opts, CONTROL[1]))
        for sigma in SIGMAS:
            runs.append(baseline if sigma == CONTROL[0] else new_run(opts, baseline["seed"], sigma, 4))
    return source, digest, runs


def aggregate(report, sigma, batch):
    opts = report["options"]
    runs = [r for r in report["runs"] if r["case"] == case(sigma, batch)]
    group = lozo_sweep.aggregate_runs(opts, runs)
    if group is None:
        return None
    step = matched_step(opts, batch)
    matched = None
    if step is not None:
        matched = next((r for r in group["curve"] if r["step"] == step), None)
        if not matched or matched["samples"] != opts["steps"] * opts["batch_size"]:
            raise ValueError("missing or misaligned equal-sample evaluation")
    group.update(sigma=sigma, batch_size=batch, matched=matched)
    return group


def select(groups, at, param):
    """Break exact ties by CE, then smaller sigma or batch."""
    return min(groups, key=lambda g: (-g[at]["summed_correct"], g[at]["loss"], g[param]))[param]


def summary(report):
    ctrl = aggregate(report, *CONTROL)
    if ctrl is None:
        raise ValueError("missing cosine D control")
    sigmas = [g for sigma in SIGMAS if (g := aggregate(report, sigma, 4)) is not None]
    result = dict(sigmas=sigmas, batches=[], selected_sigma=None, best_batch_steps=None,
                  best_batch_samples=None)
    for g in sigmas:
        lozo_sweep.compare(g, ctrl, ctrl)
    if len(sigmas) < len(SIGMAS):
        return result
    sigma = result["selected_sigma"] = select(sigmas, "final", "sigma")
    first = next(g for g in sigmas if g["sigma"] == sigma)
    batches = result["batches"]
    for size in BATCHES:
        g = aggregate(report, sigma, size)
        if g is not None:
            lozo_sweep.compare(g, first, ctrl)
            if g["matched"]:
                g["matched_pp"] = [100*(a-b) for a, b in zip(g["matched"]["scores"], first["final"]["scores"])]
            batches.append(g)
    if len(batches) == len(BATCHES):
        result["best_batch_steps"] = select(batches, "final", "batch_size")
        if all(g["matched"] for g in batches):
            result["best_batch_samples"] = select(batches, "matched", "batch_size")
    return result


def training_seeds(report):
    """Finish all seeds of each batch size before increasing the batch size."""
    opts = report["options"]
    if "selected_sigma" not in report:
        yield from opts["seeds"]
        sigma = summary(report)["selected_sigma"]
        if sigma is None:
            return
        report["selected_sigma"] = sigma
        print(f"选中 sigma={sigma:g}，开始批大小对照", flush=True)
    elif summary(report)["selected_sigma"] != report["selected_sigma"]:
        raise ValueError("sigma selection changed on resume")
    sigma = report["selected_sigma"]
    for batch in BATCHES[1:]:
        planned = [r for r in report["runs"] if r["case"] == case(sigma, batch)]
        if not planned:
            planned = [new_run(opts, seed, sigma, batch) for seed in opts["seeds"]]
            report["runs"].extend(planned)
        if [r["seed"] for r in planned] != opts["seeds"]:
            raise ValueError("inconsistent batch seed list")
        yield from (r["seed"] for r in planned if r["status"] == "running")


def show(report):
    opts = report["options"]
    extra = [r for r in report["runs"] if not r.get("source_case")]
    done = sum(r["status"] == "completed" for r in extra)
    total = (len(SIGMAS)+len(BATCHES)-2)*len(opts["seeds"])
    print(f'{report["status"]} | 新增完成 {done}/{total} | 种子 {opts["seeds"]} | '
          f'每组 {opts["steps"]} 步，{opts["steps"]*2} 次训练查询，余弦周期 {opts["cosine_steps"]}')
    for r in extra:
        if r["status"] != "completed" and "attempted_step" in r:
            saved = r["observations"][-1]["step"] if r["observations"] else 0
            print(r["case"], r["seed"], r["status"], "进度", r["attempted_step"],
                  "已保存", saved, r.get("error", ""))
    initial = report["initial_validation"]
    print(f'训练前 | 验证 {initial["samples"]} 张 | Top-1 {initial["top1"]:.2%} | CE {initial["loss"]:.6f}')
    result = summary(report)
    for label, key in (("扰动尺度对照，bs=4", "sigmas"), ("相同更新步数，配对相对选中尺度的 bs=4", "batches"),
                       ("相同训练样本量，配对相对选中尺度的 bs=4", "matched")):
        matched = key == "matched"
        groups = [g for g in result["batches"] if g["matched"]] if matched else result[key]
        if not groups:
            continue
        print(label)
        for g in groups:
            f = g["matched" if matched else "final"]
            paired = g["matched_pp" if matched else "paired_pp"]
            spread = f' ± {f["std"]:.2%}' if f["std"] is not None else ""
            audit = "" if matched else f' | 较 D {g["vs_d_pp"]:+.2f} pp | GeLU 越界 {g["gelu_calls"]}'
            print(f'σ={g["sigma"]:g} bs={g["batch_size"]:>2} | {f["step"]} 步 | 查询 {f["queries"]} '
                  f'| 样本 {f["samples"]} | Top-1 {f["top1"]:.2%}{spread} | CE {f["loss"]:.6f} '
                  f'| 配对 {[round(d, 2) for d in paired]} pp{audit}')
    if result["selected_sigma"] is not None:
        print("选中 sigma", result["selected_sigma"])
    if result["best_batch_steps"] is not None:
        print("等步数最高 Top-1 对应的 bs", result["best_batch_steps"])
    if result["best_batch_samples"] is not None:
        print("等样本量最高 Top-1 对应的 bs", result["best_batch_samples"])
