"""Standard-library summary of paired LOZO frozen-center descent trials."""
from statistics import mean, median


FORMAT = "cifar10_lozo_guidance_v1"
ARMS = ("random", "history", "mixed")
ALPHA = .5
DISTANCE = .0133   # Approximate mean realized step in the prior momentum study.
GAINS = ("prior_gain", "signed_gain", "lozo_gain")


def counts(opts, centers):
    replay = opts["replay_steps"]*centers
    pairs = opts["pairs"]*centers
    probes = 2*len(ARMS)*pairs
    checks = (1+3*len(ARMS))*pairs
    return dict(replay_updates=replay, replay_forwards=2*replay, probe_forwards=probes,
                check_forwards=checks, total_forwards=2*replay+probes+checks,
                backwards=0, trial_updates_committed=0)


def metrics(pairs):
    result = {}
    for name in ARMS:
        rows = [pair["arms"][name] for pair in pairs]
        group = dict(mean_step_l2=mean(r["step_l2"] for r in rows))
        for metric in GAINS:
            values = [r[metric] for r in rows]
            differences = [v-p["arms"]["random"][metric] for v, p in zip(values, pairs)]
            group[metric] = dict(gain=mean(values), median=median(values),
                                 success=mean(v > 0 for v in values),
                                 paired=mean(differences), wins=mean(v > 0 for v in differences))
        result[name] = group
    return result


def summary(report):
    opts = report["options"]
    centers = report["centers"]
    expected = [(seed, step) for seed in opts["seeds"] for step in opts["anchors"]]
    if ([(c["seed"], c["anchor"]) for c in centers] != expected
            or any(len(c["pairs"]) != opts["pairs"] for c in centers)):
        raise ValueError("need all paired LOZO guidance centers")
    return dict(overall=metrics([p for c in centers for p in c["pairs"]]),
                by_seed={str(seed): metrics([p for c in centers if c["seed"] == seed for p in c["pairs"]])
                         for seed in opts["seeds"]},
                by_step={str(step+opts["replay_steps"]): metrics(
                    [p for c in centers if c["anchor"] == step for p in c["pairs"]])
                         for step in opts["anchors"]})


def show(report):
    opts, centers = report["options"], report["centers"]
    total = len(opts["anchors"])*len(opts["seeds"])
    print(f'{report["status"]} | 已完成 {len(centers)}/{total} | 种子 {opts["seeds"]} | '
          f'每个冻结点 {opts["pairs"]} 对批次 | α={opts["alpha"]} | 等步长 L2={opts["distance"]}')
    print("已完成部分开销", report["counts"])
    if "progress" in report:
        p = report["progress"]
        print(p["seed"], "冻结步", p["step"], "已探测", p["pairs_done"], p.get("error", ""))
    if centers:
        for key, label in (("replay_audit", "重放"), ("range_audit", "诊断")):
            print(f'GeLU {label}越界调用 {sum(c[key]["gelu_out_of_range_calls"] for c in centers)} | '
                  f'最大绝对值 {max(c[key]["gelu_max_abs"] for c in centers):.5f}')
    if report["status"] != "completed":
        return
    result = summary(report)
    print("独立批次 CE 降幅为正表示改善，配对差按种子顺序相对 random 计算")
    for key, label in zip(GAINS, ("直接沿负方向", "差分选符号后等步长", "按 LOZO 系数试走")):
        print(label)
        for arm, group in result["overall"].items():
            m = group[key]
            info = ""
            if arm != "random":
                deltas = ", ".join(f'{s[arm][key]["paired"]:+.3e}' for s in result["by_seed"].values())
                info = f' | 较随机 {m["paired"]:+.3e} [{deltas}] | 胜率 {m["wins"]:.2%}'
            if key == "lozo_gain":
                info += f' | 平均步长 {group["mean_step_l2"]:.5f}'
            print(f'  {arm:<8} 平均降幅 {m["gain"]:+.4e} | 中位数 {m["median"]:+.4e} | '
                  f'降损率 {m["success"]:.2%}{info}')
    for step, groups in result["by_step"].items():
        print("冻结步", step, "LOZO 平均降幅", "  ".join(
            f'{arm} {group["lozo_gain"]["gain"]:+.3e}' for arm, group in groups.items()))
