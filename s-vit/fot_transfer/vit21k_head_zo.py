"""Two-query LOZO from a zero CIFAR-10 head on frozen public ViT-B/16 CLS features."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from .calibrate import emit
from .data import CIFAR10_CLASSES, digest
from .full_zo import Directions
from .vit21k_probe import CHECKPOINT_SHA256


def load_features(probe):
    report = json.loads((probe / "report.json").read_text())
    cache = torch.load(probe / "features.pt", weights_only=True, map_location="cpu")
    if (report["status"] != "completed" or report["backbone_updates"] != 0
            or report["official_test_read"] or report["checkpoint_sha256"] != CHECKPOINT_SHA256
            or tuple(report["classes"]) != CIFAR10_CLASSES
            or any(cache["meta"][k] != report[k] for k in
                   ("archive_sha256", "split_sha256", "checkpoint_sha256", "classes"))):
        raise ValueError("Expected matching completed ImageNet-21K probe features")
    for key in ("public", "val"):
        x, y = cache[key]
        if (x.shape != (5000, 768) or x.dtype != torch.float64 or not torch.isfinite(x).all()
                or y.shape != (5000,) or y.dtype != torch.long or torch.bincount(y).tolist() != [500]*10):
            raise ValueError(f"Invalid {key} features or labels")
    return cache


@torch.no_grad()
def head_step(params, x, y, sampler, step, sigma, lr):
    direction = sampler.sample(params, step)

    def loss(scale):
        w = params["weight"] + scale * direction["weight"]
        b = params["bias"] + scale * direction["bias"]
        return F.cross_entropy(F.linear(x, w, b), y).item()

    plus, minus = loss(sigma), loss(-sigma)
    coefficient = (plus - minus) / (2 * sigma * sampler.rank)
    if not math.isfinite(coefficient):
        raise ArithmeticError(f"Non-finite LOZO coefficient at step {step}")
    for k in params:
        params[k].add_(direction[k], alpha=-lr * coefficient)
    return (plus + minus) / 2


def evaluate(params, data):
    x, y = data
    logits = F.linear(x, params["weight"], params["bias"])
    correct = logits.argmax(1).eq(y).sum().item()
    return dict(samples=len(y), correct=correct, top1=correct / len(y),
                loss=F.cross_entropy(logits, y).item())


@torch.no_grad()
def train(cache, a, seed, root):
    x, y = cache["public"]
    params = {"weight": x.new_zeros(10, x.shape[1]), "bias": x.new_zeros(10)}
    sampler = Directions("lozo", seed, a.rank, a.interval)
    rng = torch.Generator().manual_seed(seed)
    initial = evaluate(params, cache["val"])
    rows = []
    step = samples = window = 0
    total = 0.0
    while step < a.steps:
        for ids in torch.randperm(len(y), generator=rng).split(a.batch_size):
            step += 1
            total += len(ids) * head_step(params, x[ids], y[ids], sampler, step, a.sigma, a.lr)
            samples += len(ids)
            window += len(ids)
            if step in (100, 500, 1000, 2000, 4800, a.steps) or step % 2500 == 0:
                row = dict(step=step, samples=samples, head_queries=2*step,
                           mean_perturbed_ce=total / window, validation=evaluate(params, cache["val"]))
                rows.append(row)
                emit("step_evaluation", seed=seed, **row)
                total = window = 0
            if step == a.steps:
                break
    torch.save(dict(format="cifar10_vit21k_zo_head_v1", seed=seed, step=step,
                    **params, **cache["meta"]), root / f"head-{seed}.pt")
    return dict(seed=seed, initial=initial, observations=rows, final=rows[-1]["validation"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[20261108, 20261109, 20261110])
    p.add_argument("--steps", type=int, default=20000)
    p.set_defaults(lr=1e-4, sigma=0.001, rank=4, interval=100, batch_size=64)
    a = p.parse_args()
    if a.steps < 1 or min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Expected positive steps and distinct non-negative seeds")
    torch.set_num_threads(1)
    probe, root = Path(a.probe), Path(a.output)
    cache = load_features(probe)
    root.mkdir(parents=True, mode=0o700)
    runs = [train(cache, a, seed, root) for seed in a.seeds]
    scores = [r["final"]["top1"] for r in runs]
    summary = dict(mean_top1=statistics.mean(scores),
                   std_top1=statistics.stdev(scores) if len(scores) > 1 else None,
                   mean_ce=statistics.mean(r["final"]["loss"] for r in runs))
    report = dict(status="completed", options=vars(a), selection="fixed last step",
                  features_sha256=digest(probe / "features.pt"), **cache["meta"],
                  trainable_parameters=7690, backbone_updates=0, backwards=0,
                  official_test_read=False, runs=runs, **summary)
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    emit("complete", report=str(root / "report.json"), **summary)


if __name__ == "__main__":
    main()
