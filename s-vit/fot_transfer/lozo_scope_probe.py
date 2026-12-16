"""Offline sensitivity audit at the initial weights. No optimization or test data."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.model import forward
from .common import install_head, load_data, load_head, source_model
from .full_zo import Directions
from .grid_fot import save_report, training_stream


PARTS = ("all", "stem", "first3", "middle3", "last3", "norm+head")


def part(key):
    if key.startswith("b"):
        return PARTS[2+int(key.split(".")[0][1:])//3]
    return "norm+head" if key.startswith(("norm.", "head.")) else "stem"


@torch.no_grad()
def measure(spec, params, ops, z, x, y, zero, sigma):
    """Hold data, center and the direction of each individual tensor fixed."""
    deltas = {}
    try:
        for name in PARTS:
            pair = []
            for scale in (sigma, -sigma):
                ops.params = {k: torch.add(p, z[k], alpha=scale) if name == "all" or part(k) == name else p
                              for k, p in params.items()}
                pair.append(F.cross_entropy(forward(spec, ops, x, zero), y))
            deltas[name] = (pair[0]-pair[1]).item()
    finally:
        ops.params = params
    return deltas


def summarize(rows):
    values = torch.tensor([[row["delta"][k] for k in PARTS] for row in rows], dtype=torch.float64)
    overall = values[:, 0]
    magnitude = overall.norm().item()
    residual = (overall-values[:, 1:].sum(1)).norm().item()/magnitude if magnitude else None
    parts = {}
    for name, column in zip(PARTS, values.T):
        parts[name] = dict(mean_abs=column.abs().mean().item(), opposite=int((column*overall < 0).sum()),
                           ties=int((column*overall == 0).sum()))
    return dict(parts=parts, relative_residual=residual)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "splits", "checkpoint", "fixed-student", "mpcvit-root", "head", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = parser.parse_args(argv)
    root = Path(a.output)
    if root.exists():
        raise FileExistsError("use a new directory for the diagnostic")
    a.batch_size = 4
    seeds = [20261108, 20261109, 20261110]
    sigma = .002
    archive, split, data = load_data(a.archive, a.splits, include_test=False)
    head = load_head(a, split)
    spec, params = install_head(*source_model(a), head)
    if len(spec["blocks"]) != 9:
        raise ValueError("expected nine transformer blocks")
    params = {k: p.detach().to(a.device) for k, p in params.items()}
    zero = params["cls"].new_zeros(spec["patches"], spec["dim"])
    ops = AccuracyPlainOps(params, head["allow_plaintext_gelu_out_of_range"])
    rows = []
    for seed in seeds:
        sampler = Directions("lozo", seed, 4, 100)
        stream = training_stream(data, a, seed, 0)
        for step in range(1, 7):
            _, owner, x, y = next(stream)
            delta = measure(spec, params, ops, sampler.sample(params, step),
                            x.to(a.device), y.to(a.device), zero, sigma)
            rows.append(dict(seed=seed, step=step, owner=owner, delta=delta))
    summary = summarize(rows)
    hashes = {k: file_sha256(getattr(a, k)) for k in ("splits", "head", "fixed_student", "checkpoint")}
    hashes["archive"] = archive["archive_sha256"]
    queries = 2*len(PARTS)*len(rows)
    root.mkdir(mode=0o700, parents=True)
    save_report(root, dict(format="cifar10_lozo_scope_probe_v1", status="completed", hashes=hashes,
                           device=a.device, seeds=seeds, sigma=sigma, rank=4, interval=100, batch_size=4,
                           diagnostic_queries=queries, updates=0, rows=rows, summary=summary,
                           range_audit=ops.range_report()))
    print(f"固定初始权重 | {len(rows)} 批 | 独立诊断查询 {queries} | 参数更新 0")
    for name, g in summary["parts"].items():
        print(f'{name:<10} | 平均 |Δ| {g["mean_abs"]:.6f} | 与全参数异号 {g["opposite"]}/{len(rows)} '
              f'| 零值 {g["ties"]}')
    print("分段差分加和的相对残差", summary["relative_residual"])


if __name__ == "__main__":
    main()
