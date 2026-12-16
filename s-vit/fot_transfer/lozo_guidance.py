"""Paired, forward-only tests of LOZO history on held-out training batches."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.model import forward
from . import lozo_guidance_report as stats, lozo_lr, lozo_momentum_report, lozo_sigma_batch
from .common import install_head, load_data, load_head, source_model
from .full_zo import Directions, update
from .full_zo_study import restore
from .grid_fot import save_report, training_stream
from .lozo_momentum import LowRankMomentum
from .train import emit


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "splits", "checkpoint", "fixed-student", "mpcvit-root", "head", "source", "output"):
        p.add_argument("--"+key, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=4800, help="terminal step of the source panel")
    p.add_argument("--replay-steps", type=int, default=50)
    p.add_argument("--pairs", type=int, default=45, help="disjoint A/B batch pairs per frozen center")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if min(a.steps, a.replay_steps, a.pairs, a.threads) < 1 or a.pairs % 9:
        p.error("positive counts and a multiple of nine pairs required")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    a.batch_size = 4
    return a


def source_runs(a, archive, head):
    root = Path(a.source).resolve()
    raw = (root/"report.json").read_bytes()
    source = json.loads(raw)
    opts = source["options"]
    hashes = {k: file_sha256(getattr(a, k)) for k in ("head", "fixed_student", "splits", "checkpoint")}
    hashes["archive"] = archive["archive_sha256"]
    if (source["format"] != lozo_momentum_report.FORMAT or source["status"] != "completed"
            or any(source["hashes"].get(k) != v for k, v in hashes.items())
            or source["allow_gelu_out_of_range"] != head["allow_plaintext_gelu_out_of_range"]
            or opts["device"] != a.device or opts["steps"] != a.steps or opts["methods"] != ["lozo"]
            or (opts["lozo_rank"], opts["step_interval"], opts["batch_size"], opts["sigma"]) != (4, 100, 4, .002)
            or not opts["seeds"] or len(set(opts["seeds"])) != len(opts["seeds"])):
        raise ValueError("expected the matching complete LOZO momentum panel, r4 v100 BS4 sigma .002")
    runs = [r for r in source["runs"] if r["case"] == "momentum"]
    if [r["seed"] for r in runs] != opts["seeds"]:
        raise ValueError("missing or unpaired momentum runs")
    steps = list(range(opts["eval_every_steps"], a.steps+1, opts["eval_every_steps"]))
    if len(steps) < 2 or steps[-1] != a.steps or a.replay_steps >= opts["eval_every_steps"]:
        raise ValueError("need at least two snapshots and room to replay between them")
    for run in runs:
        cfg = lozo_sigma_batch.new_run(opts, run["seed"], .002, 4)["config"]
        cfg.update(optimizer="momentum", beta=lozo_momentum_report.BETA, reset_on_refresh=True)
        if (run["status"] != "completed" or run["config"] != cfg
                or [r["step"] for r in run["observations"]] != steps):
            raise ValueError("incompatible momentum schedule or missing snapshots")
        for row in run["observations"][:-1]:
            step = row["step"]
            if (not (root/row["checkpoint"]).resolve().is_relative_to(root)
                    or row["queries"] != 2*step or row["cumulative"]["samples"] != 4*step
                    or row["epoch"] != 1 or not math.isclose(row["step_lr"], lozo_lr.step_lr(cfg, step))):
                raise ValueError("invalid momentum observation")
            sampler = Directions("lozo", run["seed"], cfg["rank"], cfg["interval"])
            if sampler.refresh_step(step) != sampler.refresh_step(step+a.replay_steps+a.pairs):
                raise ValueError("replay and all draws must remain in the snapshot projection window")
    return source, runs, steps[:-1], hashlib.sha256(raw).hexdigest()


def paired_batches(stream, count, device):
    """Each nine pairs cover all ordered owner pairs with no reuse of examples."""
    def take(owner):
        epoch, actual, x, y = next(stream)
        if epoch != 1 or actual != owner or len(y) != 4:
            raise ValueError("unexpected held-out training batch")
        return owner, x.to(device), y.to(device)

    for _ in range(count//9):
        for shift in range(3):
            probes = [take(i) for i in range(3)]
            checks = [take(i) for i in range(3)]
            for i, probe in enumerate(probes):
                yield probe, checks[(i+shift) % 3]


def replay(spec, initial, data, zero, a, source, run, row):
    cfg, seed = run["config"], run["seed"]
    sampler = Directions("lozo", seed, cfg["rank"], cfg["interval"])
    state = LowRankMomentum("momentum", cfg["beta"])
    restored = AccuracyPlainOps(initial)
    start, _ = restore(Path(a.source), source, dict(run, observations=[row]), restored, state, sampler)
    # Exclude the old training/evaluation GeLU counts from the diagnostic.
    ops = AccuracyPlainOps(restored.params, source["allow_gelu_out_of_range"])
    batches = training_stream(data, a, seed, start)
    stop = start+a.replay_steps
    for step in range(start+1, stop+1):
        epoch, _, x, y = next(batches)
        if epoch != 1 or len(y) != a.batch_size:
            raise ValueError("unexpected replay batch")
        update(spec, ops, x.to(a.device), y.to(a.device), zero, sampler, step,
               cfg["sigma"], lozo_lr.step_lr(cfg, step), momentum=state)
    history = {k: (m @ sampler.bases[k].T).reshape_as(ops.params[k]) if k in sampler.bases else m
               for k, m in state.buffers.items()}
    return ops, sampler, history


def norm(direction):
    value = torch.stack([v.norm() for v in direction.values()]).norm().item()
    if not 0 < value < math.inf:
        raise ArithmeticError("zero or nonfinite LOZO direction")
    return value


def matched(random, history, alpha):
    # Match in the lifted weight space, including vectors. The random arm keeps
    # exactly the original LOZO draw. Linear mixing preserves the common basis.
    length = norm(random)
    scale = length/norm(history)
    aligned = {k: h*scale for k, h in history.items()}
    mixed = {k: z*math.sqrt(1-alpha**2) + alpha*aligned[k] for k, z in random.items()}
    scale = length/norm(mixed)
    return length, dict(random=random, history=aligned, mixed={k: v*scale for k, v in mixed.items()})


@torch.no_grad()
def compare(spec, ops, zero, probe, check, random, history, cfg, lr):
    center = ops.params
    length, arms = matched(random, history, stats.ALPHA)

    def loss(batch):
        _, x, y = batch
        return F.cross_entropy(forward(spec, ops, x, zero), y)

    base = loss(check).item()
    result = dict(probe_owner=probe[0], check_owner=check[0], base_ce=base, norm=length, arms={})
    for name, direction in arms.items():
        def shifted(batch, scale):
            ops.params = {k: torch.add(p, direction[k], alpha=scale) for k, p in center.items()}
            return loss(batch)

        try:
            plus, minus = torch.stack((shifted(probe, cfg["sigma"]), shifted(probe, -cfg["sigma"]))).tolist()
            c = (plus-minus)/(2*cfg["sigma"]*cfg["rank"])
            if not math.isfinite(c):
                raise ArithmeticError("nonfinite LOZO probe")
            # The check batch never determines the direction, sign or step size.
            d = stats.DISTANCE/length
            down, up, trial = torch.stack((shifted(check, -d), shifted(check, d),
                                          shifted(check, -lr*c))).tolist()
        finally:
            ops.params = center
        if not all(map(math.isfinite, (base, down, up, trial))):
            raise ArithmeticError("nonfinite LOZO trial")
        signed = down if c > 0 else up if c < 0 else base
        result["arms"][name] = dict(c=c, prior_gain=base-down, signed_gain=base-signed,
                                    lozo_gain=base-trial, step_l2=lr*abs(c)*length)
    return result


@torch.no_grad()
def audit(a):
    root = Path(a.output)
    if root.exists() and not a.resume:
        raise FileExistsError("choose a fresh output directory or --resume")
    archive, split, data = load_data(a.archive, a.splits, include_test=False)
    head = load_head(a, split)
    source, runs, anchors, digest = source_runs(a, archive, head)
    spec, initial = install_head(*source_model(a), head)
    initial = {k: p.detach().to(a.device) for k, p in initial.items()}
    zero = initial["cls"].new_zeros(spec["patches"], spec["dim"])
    # Last complete rotations in epoch one, disjoint from the entire training prefix.
    end = 3*min(len(data[f"party-{i}"])//a.batch_size for i in range(3))
    offset = end-2*a.pairs*len(anchors)
    if offset < a.steps:
        raise ValueError("not enough unused full training batches")
    options = dict(source_sha256=digest, seeds=[r["seed"] for r in runs], anchors=anchors,
                   pairs=a.pairs, offset=offset, replay_steps=a.replay_steps, batch_size=a.batch_size,
                   device=a.device, threads=a.threads, alpha=stats.ALPHA, distance=stats.DISTANCE,
                   sigma=.002, rank=4, interval=100)
    if a.resume:
        report = json.loads((root/"report.json").read_text())
        if report["format"] != stats.FORMAT or report["options"] != options:
            raise ValueError("resume requires the same source report and audit settings")
    else:
        root.mkdir(parents=True, mode=0o700)
        report = dict(format=stats.FORMAT, source=str(Path(a.source).resolve()), options=options,
                      hashes=source["hashes"], status="running", centers=[], counts=stats.counts(options, 0))
        save_report(root, report)
    plan = [(run, i, row) for run in runs for i, row in enumerate(run["observations"][:-1])]
    done = report["centers"]
    if len(done) > len(plan):
        raise ValueError("unexpected extra centers")
    for center, (run, i, row) in zip(done, plan):
        if (center["seed"] != run["seed"] or center["anchor"] != row["step"]
                or center["checkpoint_sha256"] != row["sha256"] or len(center["pairs"]) != a.pairs):
            raise ValueError("inconsistent completed centers")
    current_seed = None
    for run, i, row in plan[len(done):]:
        seed, step = run["seed"], row["step"]+a.replay_steps
        start = offset+2*a.pairs*i
        if current_seed != seed:
            stream = training_stream(data, a, seed, start)
            current_seed = seed
        progress = dict(seed=seed, step=step, pairs_done=0)
        report.update(status="running", progress=progress)
        save_report(root, report)
        emit("guidance_replay", **progress, anchor=row["step"])
        try:
            replayed, sampler, history = replay(spec, initial, data, zero, a, source, run, row)
            ops = AccuracyPlainOps(replayed.params, source["allow_gelu_out_of_range"])
            lr = lozo_lr.step_lr(run["config"], step+1)
            pairs = []
            for j, (probe, check) in enumerate(paired_batches(stream, a.pairs, a.device), 1):
                # Independent draws within this same V. Each trial starts at W_step.
                random = sampler.sample(ops.params, step+j)
                pairs.append(compare(spec, ops, zero, probe, check, random, history, run["config"], lr))
                if j % 9 == 0:
                    progress.update(pairs_done=j)
                    save_report(root, report)
                    emit("guidance_progress", **progress, total=a.pairs)
        except ArithmeticError as exc:
            report.update(status="range_failure")
            progress.update(error=str(exc))
            save_report(root, report)
            raise
        done.append(dict(seed=seed, step=step, anchor=row["step"], refresh=sampler.refresh,
                         checkpoint_sha256=row["sha256"], offset=start, lr=lr, pairs=pairs,
                         replay_audit=replayed.range_report(), range_audit=ops.range_report()))
        report.pop("progress")
        report["counts"] = stats.counts(options, len(done))
        save_report(root, report)
        emit("guidance_center", seed=seed, step=step, metrics=stats.metrics(pairs))
    report.update(status="completed", summary=stats.summary(report))
    save_report(root, report)
    stats.show(report)


def main(argv=None):
    a = arguments(argv)
    torch.set_num_threads(a.threads)
    audit(a)


if __name__ == "__main__":
    main()
