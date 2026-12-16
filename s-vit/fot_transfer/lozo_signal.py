"""Frozen-point LOZO audit. Backpropagation is diagnostic only. No model updates."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.model import forward
from . import lozo_followup, lozo_sigma_batch, lozo_signal_report as stats
from .common import install_head, load_data, load_head, source_model
from .full_zo import Directions
from .full_zo_study import restore
from .grid_fot import save_report, training_stream
from .train import emit


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "splits", "checkpoint", "fixed-student", "mpcvit-root", "head", "source", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=4800, help="expected last step of the original control")
    p.add_argument("--probe-batches", type=int, default=12)
    p.add_argument("--reference-batches", type=int, default=48)
    p.add_argument("--directions", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.probe_batches < 6 or a.probe_batches % 3 or a.reference_batches < 6 or a.reference_batches % 6:
        p.error("need at least six batches per set, probes in multiples of 3 and references in multiples of 6")
    if min(a.steps, a.directions, a.threads) < 1 or a.steps % 2:
        p.error("positive counts and even terminal step required")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    a.batch_size = 4
    return a


def source_runs(a, archive, head):
    directory = Path(a.source).resolve()
    raw = (directory / "report.json").read_bytes()
    report = json.loads(raw)
    opts = report["options"]
    hashes = {k: file_sha256(getattr(a, k)) for k in ("head", "fixed_student", "splits", "checkpoint")}
    hashes["archive"] = archive["archive_sha256"]
    if (report["format"] != lozo_sigma_batch.FORMAT or report["status"] != "completed"
            or any(report["hashes"].get(k) != v for k, v in hashes.items())
            or report["allow_gelu_out_of_range"] != head["allow_plaintext_gelu_out_of_range"]
            or opts["methods"] != ["lozo"] or opts["steps"] != a.steps or opts["device"] != a.device
            or (opts["lozo_rank"], opts["step_interval"], opts["batch_size"]) != (4, 100, 4)
            or not opts["seeds"] or len(set(opts["seeds"])) != len(opts["seeds"])):
        raise ValueError("expected matching completed sigma/batch panel, r4 v100 BS4")
    runs = list(lozo_followup.prefix_runs(directory, report, stats.SIGMA))
    for run in runs:
        if not any(row["step"] == a.steps//2 for row in run["observations"]):
            raise ValueError("missing midpoint checkpoint")
    return report, runs, hashlib.sha256(raw).hexdigest()


def sample_batches(data, a, seed):
    # The paired checkpoints have all seen at most the first a.steps batches.
    # Require complete, distinct batches from the rest of epoch 1.
    count = a.probe_batches + a.reference_batches
    if (a.steps+count+2)//3 * a.batch_size > min(len(data[f"party-{i}"]) for i in range(3)):
        raise ValueError("not enough unused full batches per party in the first epoch")
    stream = training_stream(data, a, seed, a.steps)
    batches = []
    for i in range(count):
        epoch, owner, x, y = next(stream)
        if epoch != 1 or owner != (i+a.steps) % 3 or len(y) != a.batch_size:
            raise ValueError("unexpected LOZO data stream")
        batches.append((owner, x.to(a.device), y.to(a.device)))
    return batches[:a.probe_batches], batches[a.probe_batches:]


def flat(tensors):
    return torch.cat([p.reshape(-1) for p in tensors])


@torch.enable_grad()
def gradient(spec, ops, x, y, zero):
    center = ops.params
    try:
        ops.params = {k: p.detach().requires_grad_(True) for k, p in center.items()}
        loss = F.cross_entropy(forward(spec, ops, x, zero), y)
        grad = flat(torch.autograd.grad(loss, tuple(ops.params.values())))
        if not torch.isfinite(grad).all():
            raise ArithmeticError("nonfinite oracle gradient")
        return loss.item(), grad
    finally:
        ops.params = center


@torch.no_grad()
def finite(spec, ops, z, probe, zero, sigma):
    center = ops.params
    pair = []
    try:
        for sign in (1, -1):
            ops.params = {k: torch.add(v, z[k], alpha=sign*sigma) for k, v in center.items()}
            pair.append(torch.stack([F.cross_entropy(forward(spec, ops, x, zero), y) for _, x, y in probe]))
    finally:
        ops.params = center
    return ((pair[0]-pair[1])/(2*sigma)).tolist()


def cosine(x, y):
    return stats.ratio(x.dot(y).item(), (x.norm()*y.norm()).item())


@torch.no_grad()
def measure(spec, ops, zero, probe, reference, seed, step, directions, progress):
    # Average the two disjoint reference halves separately to check their reliability.
    halves = []
    for part in (reference[:len(reference)//2], reference[len(reference)//2:]):
        total = None
        for _, x, y in part:
            _, g = gradient(spec, ops, x, y, zero)
            if total is None:
                total = torch.zeros_like(g)
            total.add_(g)
        halves.append(total/len(part))
    ref = (halves[0]+halves[1])/2
    matrix = ref.new_empty(len(probe), ref.numel())
    batches = []
    for i, (owner, x, y) in enumerate(probe):
        loss, g = gradient(spec, ops, x, y, zero)
        matrix[i].copy_(g)
        batches.append(dict(owner=owner, loss=loss, grad_norm=g.norm().item(), reference_cosine=cosine(g, ref)))

    # Disjoint from all training steps. Each direction uses its own projection.
    sampler = Directions("lozo", seed, 4, 100)
    rows = []
    for i in range(directions):
        index = 1000000 + 100*i
        z = sampler.sample(ops.params, index)
        v = flat(z.values())
        rows.append(dict(direction_index=index, z_norm=v.norm().item(), exact=(matrix@v).tolist(),
                         reference=ref.dot(v).item(),
                         train_sigma=finite(spec, ops, z, probe, zero, stats.SIGMA),
                         check_sigma=finite(spec, ops, z, probe, zero, stats.CHECK_SIGMA)))
        progress(i+1)
    result = dict(seed=seed, step=step, batches=batches, reference_norm=ref.norm().item(),
                  half_cosine=cosine(*halves), directions=rows, range_audit=ops.range_report())
    result["metrics"] = stats.summarize(result)
    return result


def counts(a, completed):
    base = completed*(a.probe_batches + a.reference_batches)
    fd = completed*4*a.probe_batches*a.directions
    return dict(perturbed_forwards=fd, oracle_forwards=base, backwards=base,
                total_forwards=base+fd, updates=0)


def audit(a):
    root = Path(a.output)
    if root.exists() and not a.resume:
        raise FileExistsError("use a new output directory or --resume")
    archive, split, data = load_data(a.archive, a.splits, include_test=False)
    head = load_head(a, split)
    src, runs, digest = source_runs(a, archive, head)
    spec, initial = install_head(*source_model(a), head)
    initial = {k: p.detach().to(a.device) for k, p in initial.items()}
    zero = initial["cls"].new_zeros(spec["patches"], spec["dim"])
    seeds = [r["seed"] for r in runs]
    targets = [0, a.steps//2, a.steps]
    opts = dict(seeds=seeds, centers=targets, device=a.device, directions=a.directions,
                probe_batches=a.probe_batches, reference_batches=a.reference_batches,
                batch_size=a.batch_size, sigma=stats.SIGMA, check_sigma=stats.CHECK_SIGMA,
                rank=4, interval=100, source_sha256=digest)
    if a.resume:
        report = json.loads((root / "report.json").read_text())
        if report["format"] != stats.FORMAT or report["options"] != opts:
            raise ValueError("resume requires identical source report and diagnostic settings")
        for center in report["centers"]:
            center["metrics"] = stats.summarize(center)
    else:
        root.mkdir(mode=0o700, parents=True)
        report = dict(format=stats.FORMAT, options=opts, centers=[], status="running",
                      source=str(Path(a.source).resolve()), hashes=src["hashes"], counts=counts(a, 0),
                      scope="Plaintext frozen-point diagnostics on unused training batches. No updates.")
        save_report(root, report)

    plan = [(step, seed) for step in targets for seed in seeds]
    done = [(c["step"], c["seed"]) for c in report["centers"]]
    if plan[:len(done)] != done:
        raise ValueError("unpaired or out-of-order centers on resume")
    samples = {}
    for step, seed in plan[len(done):]:
        run = runs[seeds.index(seed)]
        params = initial
        checkpoint = None
        if step:
            observation = next(row for row in run["observations"] if row["step"] == step)
            checkpoint = observation["sha256"]
            restored = AccuracyPlainOps(initial)
            restore(Path(a.source), src, dict(run, observations=[observation]), restored)
            params = restored.params
        if seed not in samples:
            samples[seed] = sample_batches(data, a, seed)
        ops = AccuracyPlainOps(params, src["allow_gelu_out_of_range"])

        def progress(n):
            if n == 0 or n == a.directions or n % 4 == 0:
                report.update(status="running", progress=dict(seed=seed, step=step, directions_done=n))
                save_report(root, report)
                emit("lozo_signal", **report["progress"], total=a.directions)

        progress(0)
        try:
            center = measure(spec, ops, zero, *samples[seed], seed, step, a.directions, progress)
        except ArithmeticError as exc:
            report.update(status="range_failure")
            report["progress"].update(error=str(exc), range_audit=ops.range_report())
            save_report(root, report)
            raise
        center["checkpoint_sha256"] = checkpoint
        report["centers"].append(center)
        report.pop("progress")
        report["counts"] = counts(a, len(report["centers"]))
        save_report(root, report)
    report.update(status="completed", summary={str(step): stats.average(
        [c for c in report["centers"] if c["step"] == step]) for step in targets})
    save_report(root, report)
    stats.show(report)


def main(argv=None):
    a = arguments(argv)
    torch.set_num_threads(a.threads)
    audit(a)


if __name__ == "__main__":
    main()
