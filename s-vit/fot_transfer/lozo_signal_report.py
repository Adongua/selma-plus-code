"""Offline LOZO measurements. No torch dependency for inspecting reports."""
import itertools
import math
import statistics

FORMAT = "cifar10_lozo_signal_v1"
SIGMA = .002
CHECK_SIGMA = .00002


def ratio(a, b):
    return a/b if b else None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def comparisons(pairs):
    opposite = nonzero = ties = 0
    for x, y in pairs:
        if not x or not y:
            ties += 1
            continue
        nonzero += 1
        opposite += (x > 0) != (y > 0)
    return dict(opposite=opposite, nonzero=nonzero, zeros=ties,
                disagreement=ratio(opposite, nonzero), agreement=ratio(nonzero-opposite, nonzero))


def metrics(rows, batches, reference_norm, key):
    """Each direction is shared by all probe batches. Use the same pairs for every estimator."""
    def pairwise(same_owner=None):
        return comparisons((r[key][i], r[key][j]) for r in rows
                           for i, j in itertools.combinations(range(len(batches)), 2)
                           if same_owner is None or
                           (batches[i]["owner"] == batches[j]["owner"]) == same_owner)

    # The positive factor 1/r cancels in a cosine. Do not treat a zero estimate as aligned.
    points = [(r[key][i], r["exact"][i], r["reference"], r["z_norm"], b["grad_norm"])
              for r in rows for i, b in enumerate(batches)]
    err2 = sum((d-t)**2 for d, t, *_ in points)
    true2 = sum(t*t for _, t, *_ in points)
    # Within the same owner and direction, only the minibatch changes. Use the
    # actual squared LOZO norm as weight. This is a descriptive sample fraction.
    owners = {b["owner"] for b in batches}
    within = energy = 0.
    for row in rows:
        for owner in owners:
            subset = [d for d, b in zip(row[key], batches, strict=True) if b["owner"] == owner]
            center = statistics.mean(subset)
            within += row["z_norm"]**2 * sum((d-center)**2 for d in subset)
            energy += row["z_norm"]**2 * sum(d*d for d in subset)

    def cosine(value, dot, z, g):
        return ratio(math.copysign(1., value)*dot, z*g) if value else None

    return dict(batch_pairs=pairwise(), within_owner=pairwise(True), across_owners=pairwise(False),
                same_batch=comparisons((d, t) for d, t, *_ in points),
                independent=comparisons((d, a) for d, _, a, *_ in points),
                relative_l2=ratio(math.sqrt(err2), math.sqrt(true2)),
                within_owner_energy_fraction=ratio(within, energy),
                cosine_same=mean(cosine(d, t, z, g) for d, t, _, z, g in points),
                cosine_independent=mean(cosine(d, a, z, reference_norm) for d, _, a, z, _ in points),
                mean_abs_directional=mean(abs(d) for d, *_ in points),
                mean_alignment=mean(d*a/4 for d, _, a, *_ in points))


def summarize(center):
    return {k: metrics(center["directions"], center["batches"], center["reference_norm"], k)
            for k in ("train_sigma", "check_sigma", "exact")}


def average(cases):
    """Unweighted average of completed seeds. Preserve per-seed denominators in the JSON."""
    summary = dict(half_cosine=mean(c["half_cosine"] for c in cases),
                   batch_cosine=mean(b["reference_cosine"] for c in cases for b in c["batches"]))
    for k in ("train_sigma", "check_sigma", "exact"):
        groups = [c["metrics"][k] for c in cases]
        summary[k] = {s: mean(g[s] for g in groups)
                      for s in ("relative_l2", "cosine_same", "cosine_independent", "mean_alignment",
                                "within_owner_energy_fraction")}
        for comp, field in (("batch_pairs", "disagreement"), ("within_owner", "disagreement"),
                            ("across_owners", "disagreement"), ("same_batch", "agreement"),
                            ("independent", "agreement")):
            summary[k][comp] = mean(g[comp][field] for g in groups)
    return summary


def fmt(v, kind=".2%"):
    return format(v, kind) if v is not None else "NA"


def show(report):
    opts = report["options"]
    rows = report["centers"]
    print(f'{report["status"]} | 已完成 {len(rows)}/{len(opts["seeds"])*len(opts["centers"])} | '
          f'种子 {opts["seeds"]} | 每个模型 {opts["directions"]} 个方向 | '
          f'探测 {opts["probe_batches"]} 批 | 独立参考 {opts["reference_batches"]} 批 | BS=4')
    print("已完成部分开销", report["counts"])
    if report.get("progress"):
        print("当前进度", report["progress"])
    for step in opts["centers"]:
        group = [c for c in rows if c["step"] == step]
        for c in group:
            m = c["metrics"]["train_sigma"]
            print(f'{c["seed"]} 第 {step} 步 | 跨批异号 {fmt(m["batch_pairs"]["disagreement"])} | '
                  f'同批导数同号 {fmt(m["same_batch"]["agreement"])} | '
                  f'独立参考同号 {fmt(m["independent"]["agreement"])} | '
                  f'GeLU 越界 {c["range_audit"]["gelu_out_of_range_calls"]}')
        if [c["seed"] for c in group] != opts["seeds"]:
            continue
        summary = average(group)
        print(f'第 {step} 步均值 | 参考两半梯度余弦 {fmt(summary["half_cosine"], ".4f")} | '
              f'单批与参考梯度余弦 {fmt(summary["batch_cosine"], ".4f")}')
        for key, name in (("train_sigma", "σ=0.002"), ("check_sigma", "σ=0.00002"), ("exact", "真实方向导数")):
            m = summary[key]
            print(f'  {name} | 跨批异号 {fmt(m["batch_pairs"])} '
                  f'(同方 {fmt(m["within_owner"])} 跨方 {fmt(m["across_owners"])}) | '
                  f'同方批间波动占比 {fmt(m["within_owner_energy_fraction"])} | '
                  f'同批导数同号 {fmt(m["same_batch"])} | 相对 L2 误差 {fmt(m["relative_l2"])} | '
                  f'独立参考同号 {fmt(m["independent"])} | '
                  f'估计与同批/参考梯度余弦 {fmt(m["cosine_same"], ".3e")}/{fmt(m["cosine_independent"], ".3e")} | '
                  f'参考内积 {fmt(m["mean_alignment"], ".4g")}')
