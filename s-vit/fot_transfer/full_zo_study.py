"""Paired CIFAR-10 full-model ZO-SGD. No prompts, backprop or official test data."""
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
from . import lozo_followup, lozo_lr, lozo_momentum_report, lozo_scope, lozo_sigma_batch, lozo_sweep
from .common import install_head, load_data, load_head, source_model
from .data import CifarData, balanced_subset
from .full_zo import Directions, METHODS, update
from .full_zo_report import FORMAT, show, summary
from .grid_fot import evaluate, save_report, training_stream
from .lozo_momentum import LowRankMomentum, factor_shape
from .train import emit


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "splits", "checkpoint", "fixed-student", "mpcvit-root", "head", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[20261107])
    rates = p.add_mutually_exclusive_group()
    rates.add_argument("--lrs", type=float, nargs="+")
    rates.add_argument("--select-from", help="screen directory for fixed-endpoint LR selection")
    rates.add_argument("--lozo-baseline", help="completed fixed 1e-6 LOZO control directory")
    rates.add_argument("--lozo-sweep-from", help="completed learning-rate panel with cosine D control")
    rates.add_argument("--lozo-sigma-batch-from", help="LOZO LR panel with D control for sigma and batch size")
    rates.add_argument("--lozo-sigma-wide-from", help="sigma/batch panel with the 0.002, BS=4 reference")
    rates.add_argument("--lozo-length-from", help="finished wide sigma study for 1, 2 and 3 epoch schedules")
    rates.add_argument("--lozo-scope-from", help="sigma/batch panel for the paired parameter-scope study")
    rates.add_argument("--lozo-momentum-from", help="sigma/batch panel for the paired low-rank momentum study")
    rates.add_argument("--lozo-guided-from", help="sigma/batch panel for the paired Guided LOZO training run")
    p.add_argument("--cosine-steps", type=int, help="original cosine horizon for the LOZO sweep")
    p.add_argument("--decay-after", type=int, help="last fixed step of the delayed cosine arm")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--train-eval-samples", type=int, default=256)
    p.add_argument("--eval-every-steps", type=int, default=600)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sigma", type=float)
    p.add_argument("--lozo-rank", type=int, default=4)
    p.add_argument("--subspace-rank", type=int, default=64)
    p.add_argument("--step-interval", type=int, default=100)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.lozo_length_from and a.sigma is not None:
        p.error("the LOZO length study selects sigma from its source report")
    sigma_control = a.lozo_sigma_wide_from or a.lozo_scope_from or a.lozo_momentum_from or a.lozo_guided_from
    if a.sigma is None:
        a.sigma = lozo_followup.SIGMAS[0] if sigma_control else .001
    if min(a.steps, a.batch_size, a.eval_batch_size, a.val_samples, a.eval_every_steps,
           a.log_every, a.lozo_rank, a.subspace_rank, a.step_interval, a.threads) < 1:
        p.error("counts must be positive")
    if a.train_eval_samples < 0 or min(a.seeds) < 0:
        p.error("negative training subset size or seed")
    if any(not 0 < v < math.inf for v in [a.sigma, *(a.lrs or [])]):
        p.error("lr and sigma must be finite and positive")
    if any(len(set(v)) != len(v) for v in (a.methods, a.seeds, a.lrs or [])):
        p.error("duplicate method, seed or lr")
    if a.lozo_baseline:
        if a.methods != ["lozo"] or a.decay_after is None or not (
                0 < a.decay_after < a.steps and a.decay_after % a.eval_every_steps == 0):
            p.error("use --methods lozo with --decay-after at an intermediate evaluation step")
    elif a.decay_after is not None:
        p.error("--decay-after requires --lozo-baseline")
    short = a.lozo_sweep_from or a.lozo_sigma_batch_from or sigma_control
    if short or a.lozo_length_from:
        if a.methods != ["lozo"] or (a.lozo_rank, a.step_interval) != lozo_sweep.CONTROL:
            p.error("LOZO comparisons require --methods lozo and r4/v100")
        if not a.lozo_sweep_from and a.batch_size != 4:
            p.error("this LOZO comparison requires batch size 4")
    if short:
        if not a.cosine_steps or a.steps >= a.cosine_steps or a.steps % a.eval_every_steps:
            p.error("LOZO sweep requires an evaluation step before --cosine-steps")
        if a.lozo_sigma_batch_from and a.sigma != lozo_sigma_batch.CONTROL[0]:
            p.error("sigma/batch control requires sigma=0.001")
        if sigma_control and a.sigma != lozo_followup.SIGMAS[0]:
            p.error("this LOZO control requires sigma=0.002")
    elif a.cosine_steps is not None:
        p.error("--cosine-steps requires a LOZO sweep")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    return a


def select_rates(a, hashes):
    if not a.select_from:
        # The projected perturbation has a smaller norm on most weight matrices.
        defaults = {"mezo": [3e-7, 1e-6, 3e-6], "lozo": [3e-7, 1e-6, 3e-6],
                    "subspace-mezo": [1e-6, 3e-6, 1e-5]}
        return {method: a.lrs or defaults[method] for method in a.methods}
    path = Path(a.select_from) / "report.json"
    screen = json.loads(path.read_text())
    keys = ("batch_size", "sigma", "lozo_rank", "subspace_rank", "step_interval")
    if (screen["format"] != FORMAT or screen["hashes"] != hashes
            or screen["status"] not in ("completed", "range_failure")
            or any(screen["options"][k] != getattr(a, k) for k in keys)):
        raise ValueError("screen must be finished with matching inputs and optimizer settings")
    if set(a.seeds).intersection(screen["options"]["seeds"]):
        raise ValueError("use separate confirmation seeds")
    rates = {}
    for method in a.methods:
        complete = [g for g in summary(screen) if g["method"] == method]
        if not complete:
            raise ValueError(f"no complete screen for {method}, check numerical failures")
        best = max(complete, key=lambda g: (g["top1"], -g["loss"], -g["lr"]))
        rates[method] = [best["lr"]]
    return rates


def fixed_subset(data, a, seed):
    # First examples of this seed's training stream, shared by every arm.
    if a.train_eval_samples > sum(len(data[f"party-{i}"]) for i in range(3)):
        raise ValueError("training subset exceeds one epoch")
    remaining = a.train_eval_samples
    batches = training_stream(data, a, seed, 0)
    subset = []
    while remaining:
        _, _, x, y = next(batches)
        take = min(remaining, len(y))
        subset.append((x[:take].to(a.device), y[:take].to(a.device)))
        remaining -= take
    return subset


def train_metrics(spec, ops, subset, zero):
    if not subset:
        return None
    count = correct = loss = 0
    for x, y in subset:
        logits = forward(spec, ops, x, zero)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += int(logits.argmax(1).eq(y).sum())
        count += len(y)
    return dict(samples=count, top1=correct/count, loss=loss/count, batch_queries=len(subset))


def checkpoint(root, report, run, row, params, momentum=None):
    label = run.get("case", str(run["lr"]))
    path = root / str(run["seed"]) / run["method"] / label / f"step-{row['step']:06d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same names/parameters layout as the existing full-model test evaluator.
    state = dict(names=list(params), parameters=[p.cpu() for p in params.values()],
                 step=row["step"], epoch=row["epoch"], config=run["config"], hashes=report["hashes"])
    if momentum is not None:
        state["momentum"] = momentum.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    row.update(checkpoint=str(path.relative_to(root)), sha256=file_sha256(path))


def restore(root, report, run, ops, momentum=None, sampler=None):
    if not run["observations"]:
        return 0, dict(samples=0, perturbed_ce_sum=0., max_abs_c=0., abs_delta_sum=0.,
                       abs_c_above_8=0)
    row = run["observations"][-1]
    path = root / row["checkpoint"]
    if file_sha256(path) != row["sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = run["control_config"] if row.get("from_baseline") else run["config"]
    if (saved["step"] != row["step"] or saved["names"] != list(ops.params)
            or saved["config"] != config or saved["hashes"] != report["hashes"]):
        raise ValueError("incompatible checkpoint")
    values = dict(zip(saved["names"], saved["parameters"], strict=True))
    for key, value in values.items():
        if value.shape != ops.params[key].shape or value.dtype != ops.params[key].dtype:
            raise ValueError("checkpoint parameter mismatch")
    if momentum is not None:
        momentum.restore(saved.get("momentum"), ops.params, sampler, row["step"])
    ops.params = {k: p.to(ops.params[k].device) for k, p in values.items()}
    for key in ("gelu_out_of_range_calls", "gelu_out_of_range_elements", "gelu_max_abs"):
        setattr(ops, key, row["range_audit"][key])
    return row["step"], dict(row["cumulative"])


def delta_norms(params, original):
    result = {}
    for group in ("backbone", "head"):
        norms = [torch.linalg.vector_norm(p-original[k]) for k, p in params.items()
                 if k.startswith("head.") == (group == "head")]
        result[group] = torch.linalg.vector_norm(torch.stack(norms)).item()
    return result


def train_arm(a, report, run, spec, params, data, validation, ref, subset, zero):
    root = Path(a.output)
    ops = AccuracyPlainOps(params, report["allow_gelu_out_of_range"])
    seed, method, lr = run["seed"], run["method"], run["lr"]
    sampler = Directions(method, seed, run["config"]["rank"] or 1, run["config"]["interval"])
    momentum = None
    if "optimizer" in run["config"]:
        momentum = LowRankMomentum(run["config"]["optimizer"], run["config"]["beta"],
                                   alpha=run["config"].get("alpha"))
    completed, stats = restore(root, report, run, ops, momentum, sampler)
    max_abs_lr_c = run["observations"][-1]["max_abs_lr_c"] if completed else 0.
    sigma = run["config"]["sigma"]
    batch_size = run["config"].get("batch_size", a.batch_size)
    # Only training follows the arm's batch size. The diagnostic subset stays fixed.
    stream_args = argparse.Namespace(batch_size=batch_size)
    batches = training_stream(data, stream_args, seed, completed)
    tag = dict(seed=seed, method=method, lr=lr, sigma=sigma, batch_size=batch_size)
    if "case" in run:
        tag.update(case=run["case"], schedule=run["config"]["schedule"],
                   rank=sampler.rank, interval=sampler.interval)
    target = run.get("target_step", a.steps)
    epoch_steps = report["options"].get("epoch_steps")
    phases = run.get("phases")
    emit("arm_started", **tag, completed=completed, target=target)
    for step in range(completed+1, target+1):
        run["attempted_step"] = step
        epoch, owner, x, y = next(batches)
        step_lr = lozo_lr.step_lr(run["config"], step)
        phase = phases[(step-1) % len(phases)] if phases else None
        kwargs = {"phase": phase} if phase else {}
        if momentum is not None:
            kwargs["momentum"] = momentum
        plus, minus, c = update(spec, ops, x.to(a.device), y.to(a.device), zero,
                                sampler, step, sigma, step_lr, **kwargs)
        if momentum is not None:
            stats["update_l2_sum"] = stats.get("update_l2_sum", 0.) + momentum.update_l2
            stats["raw_update_l2_sum"] = stats.get("raw_update_l2_sum", 0.) + momentum.raw_update_l2
            stats["max_update_l2"] = max(stats.get("max_update_l2", 0.), momentum.update_l2)
            if momentum.guided:
                stats["guided_steps"] = stats.get("guided_steps", 0) + int(momentum.used_history)
        if phase:
            stats["train_blocks"] = stats.get("train_blocks", 0) + phase["block_calls"]
        max_abs_lr_c = max(max_abs_lr_c, abs(step_lr*c))
        stats["samples"] += len(y)
        stats["perturbed_ce_sum"] += len(y)*(plus+minus)/2
        stats["max_abs_c"] = max(stats["max_abs_c"], abs(c))
        stats["abs_c_above_8"] += int(abs(c) > 8)
        stats["abs_delta_sum"] += abs(plus-minus)
        if step % a.log_every == 0 or step == target:
            save_report(root, report)
            emit("training_progress", **tag, step=step, step_lr=step_lr, owner=owner, queries=2*step,
                 samples=stats["samples"],
                 mean_perturbed_ce=stats["perturbed_ce_sum"]/stats["samples"],
                 max_abs_c=stats["max_abs_c"])
        epoch_end = epoch_steps and step % epoch_steps == 0
        if step % a.eval_every_steps and step != target and step != run.get("sample_step") and not epoch_end:
            continue
        train = train_metrics(spec, ops, subset, zero)
        val, _ = evaluate(spec, ops, validation, a, zero, step, ref)
        row = dict(step=step, epoch=epoch, queries=2*step, cumulative=dict(stats),
                   step_lr=step_lr, max_abs_lr_c=max_abs_lr_c,
                   training_subset=train, validation=val, range_audit=ops.range_report(),
                   parameter_delta_l2=delta_norms(ops.params, params))
        checkpoint(root, report, run, row, ops.params, momentum)
        run["observations"].append(row)
        if step == target:
            run["status"] = "completed"
        save_report(root, report)
        emit("step_evaluation", **tag, step=step, step_lr=step_lr, queries=2*step,
             samples=stats["samples"], training_subset=train,
             validation=val, parameter_delta_l2=row["parameter_delta_l2"])


def seed_runs(a, report, seed):
    if report["rates"] is None:
        yield from (r for r in report["runs"] if r["seed"] == seed)
        return
    ranks = {"mezo": None, "lozo": a.lozo_rank, "subspace-mezo": a.subspace_rank}
    for method, lrs in report["rates"].items():
        for lr in lrs:
            cfg = dict(method=method, seed=seed, lr=lr, rank=ranks[method],
                       sigma=a.sigma, interval=a.step_interval)
            run = next((r for r in report["runs"] if r["config"] == cfg), None)
            if run is None:
                run = dict(method=method, seed=seed, lr=lr, config=cfg,
                           observations=[], status="running")
                report["runs"].append(run)
            yield run


def training_groups(a, report, sweep):
    if report["format"] in (lozo_followup.WIDE, lozo_followup.LENGTH, lozo_scope.FORMAT,
                            *lozo_momentum_report.PANELS):
        # Make all paired scores available for one setting before the next, longer run.
        for case in dict.fromkeys(r["case"] for r in report["runs"]):
            for run in report["runs"]:
                if run["case"] == case and run["status"] == "running":
                    yield run["seed"], (run,)
        return
    seeds = sweep.training_seeds(report) if sweep else a.seeds
    for seed in seeds:
        yield seed, seed_runs(a, report, seed)


@torch.no_grad()
def main(argv=None):
    a = arguments(argv)
    torch.set_num_threads(a.threads)
    root = Path(a.output)
    if root.exists() and not a.resume:
        raise FileExistsError("use a new output directory or --resume")
    emit("loading", methods=a.methods, seeds=a.seeds, steps=a.steps)
    archive, split, data = load_data(a.archive, a.splits, include_test=False)
    head = load_head(a, split)
    spec, params = install_head(*source_model(a), head)
    params = {k: v.detach().to(a.device) for k, v in params.items()}
    ids = balanced_subset(data["val"].indices, archive["train"][1], a.val_samples)
    validation = CifarData(archive, "train", ids, image_size=spec["image_shape"][-1])
    hashes = {k: file_sha256(getattr(a, k)) for k in ("splits", "head", "fixed_student", "checkpoint")}
    hashes["archive"] = archive["archive_sha256"]
    hashes["validation_ids"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    options = {k: v for k, v in vars(a).items() if k not in ("resume", "log_every")}
    for key in ("lozo_sigma_batch_from", "lozo_sweep_from", "lozo_sigma_wide_from",
                "lozo_length_from", "lozo_scope_from", "lozo_momentum_from", "lozo_guided_from"):
        if not options[key]:
            options.pop(key)
    if not a.cosine_steps:
        options.pop("cosine_steps")
    sweep = lozo_sigma_batch if a.lozo_sigma_batch_from else lozo_sweep if a.lozo_sweep_from else None
    history_panel = a.lozo_momentum_from or a.lozo_guided_from
    if history_panel:
        fmt = lozo_momentum_report.GUIDED_FORMAT if a.lozo_guided_from else lozo_momentum_report.FORMAT
        control, digest, runs = lozo_momentum_report.load_control(options, hashes, fmt)
        options["sweep_source_sha256"] = digest
        rates = None
    elif a.lozo_scope_from:
        control, digest, runs = lozo_scope.load_control(options, hashes, spec, params)
        options["sweep_source_sha256"] = digest
        fmt, rates = lozo_scope.FORMAT, None
    elif a.lozo_sigma_wide_from:
        control, digest, runs = lozo_followup.wide_runs(options, hashes)
        options["sweep_source_sha256"] = digest
        fmt, rates = lozo_followup.WIDE, None
    elif a.lozo_length_from:
        epoch_steps = sum(math.ceil(len(data[f"party-{i}"])/a.batch_size) for i in range(3))
        control, digest, runs = lozo_followup.length_runs(options, hashes, epoch_steps)
        options["sweep_source_sha256"] = digest
        fmt, rates = lozo_followup.LENGTH, None
    elif sweep:
        if a.lozo_sigma_batch_from and a.steps*a.batch_size > 3*min(len(data[f"party-{i}"]) for i in range(3)):
            raise ValueError("equal-sample baseline must fit within each party's first epoch")
        control, digest, runs = sweep.load_control(options, hashes)
        options["sweep_source_sha256"] = digest
        fmt, rates = sweep.FORMAT, None
    elif a.lozo_baseline:
        control, digest, runs = lozo_lr.load_control(a, hashes, FORMAT)
        options["baseline_sha256"] = digest
        fmt, rates = lozo_lr.FORMAT, None
    else:
        # Keep the original report and resume contract for fixed-rate studies.
        options.pop("lozo_baseline")
        options.pop("decay_after")
        fmt, rates, runs = FORMAT, select_rates(a, hashes), []
    if a.resume:
        report = json.loads((root / "report.json").read_text())
        if (report["format"] != fmt or report["hashes"] != hashes
                or report["options"] != options or report["rates"] != rates):
            raise ValueError("resume requires identical settings, rates, data and weights")
        if a.lozo_scope_from or history_panel:
            for saved, planned in zip(report["runs"], runs, strict=True):
                if any(saved.get(k) != planned.get(k) for k in ("seed", "case", "config", "phases")):
                    raise ValueError("LOZO schedule changed on resume")
                if history_panel and planned.get("source_case") and saved != planned:
                    raise ValueError("LOZO reference changed on resume")
    else:
        report = dict(format=fmt, options=options, rates=rates, hashes=hashes, status="running",
                      trainable_parameters=sum(p.numel() for p in params.values()), runs=runs,
                      allow_gelu_out_of_range=bool(head["allow_plaintext_gelu_out_of_range"]),
                      scope="Plaintext validation. Training queries exclude evaluation batches.",
                      initial_training_subset={})
        if a.lozo_scope_from:
            report["model_parameters"] = report.pop("trainable_parameters")
        if history_panel:
            report["momentum_elements"] = sum(math.prod(factor_shape(p, a.lozo_rank))
                                               for p in params.values())
    ops = AccuracyPlainOps(params, report["allow_gelu_out_of_range"])
    zero = params["cls"].new_zeros(spec["patches"], spec["dim"])
    initial, ref = evaluate(spec, ops, validation, a, zero, 0)
    ref_hash = hashlib.sha256(ref.numpy().tobytes()).hexdigest()
    if rates is None and (control["reference_sha256"] != ref_hash
            or not math.isclose(control["initial_validation"]["loss"], initial["loss"], abs_tol=1e-8)
            or control["allow_gelu_out_of_range"] != report["allow_gelu_out_of_range"]):
        raise ValueError("starting validation or GeLU policy differs from LOZO control")
    if "initial_validation" in report:
        if (report["reference_sha256"] != ref_hash or
                not math.isclose(report["initial_validation"]["loss"], initial["loss"], abs_tol=1e-8)):
            raise ValueError("starting validation changed on resume")
    report.update(initial_validation=initial, initial_range_audit=ops.range_report(), reference_sha256=ref_hash)
    if not a.resume:
        root.mkdir(parents=True, mode=0o700)
        save_report(root, report)
    if history_panel:
        emit("guided_started" if a.lozo_guided_from else "momentum_started",
             **initial, cases=lozo_momentum_report.PANELS[fmt],
             alpha=next(r["config"] for r in runs if not r.get("source_case")).get("alpha"),
             beta=lozo_momentum_report.BETA, sigma=a.sigma, target=a.steps,
             cosine_steps=a.cosine_steps, momentum_elements=report["momentum_elements"])
    elif a.lozo_scope_from:
        emit("scope_started", **initial, scopes=lozo_scope.CASES, sigma=a.sigma, target=a.steps,
             cosine_steps=a.cosine_steps, model_parameters=report["model_parameters"])
    elif a.lozo_sigma_wide_from:
        emit("sigma_wide_started", **initial, sigmas=lozo_followup.SIGMAS, cosine_steps=a.cosine_steps,
             target=a.steps, baseline=a.sigma)
    elif a.lozo_length_from:
        emit("length_started", **initial, sigma=options["sigma"], epoch_steps=options["epoch_steps"],
             epochs=lozo_followup.EPOCHS, prefix_steps=options["prefix_steps"])
    elif a.lozo_sigma_batch_from:
        emit("sigma_batch_started", **initial, sigmas=lozo_sigma_batch.SIGMAS,
             batches=lozo_sigma_batch.BATCHES, cosine_steps=a.cosine_steps, target=a.steps, baseline="D")
    elif a.lozo_sweep_from:
        emit("sweep_started", **initial, ranks=lozo_sweep.RANKS, intervals=lozo_sweep.INTERVALS,
             cosine_steps=a.cosine_steps, target=a.steps, baseline="D")
    else:
        emit("initial_validation", **initial, trainable_parameters=report["trainable_parameters"],
             rates=lozo_lr.CASES if a.lozo_baseline else rates)
    for seed, group in training_groups(a, report, sweep):
        subset = fixed_subset(data, a, seed)
        if str(seed) not in report["initial_training_subset"]:
            training = train_metrics(spec, ops, subset, zero)
            report["initial_training_subset"][str(seed)] = training
            emit("initial_training_subset", seed=seed, metrics=training)
        for run in group:
            if run["status"] != "running":
                continue
            save_report(root, report)
            try:
                train_arm(a, report, run, spec, params, data, validation, ref, subset, zero)
            except ArithmeticError as exc:
                run.update(status="range_failure", error=str(exc))
                save_report(root, report)
                emit("range_failure", **run["config"], step=run["attempted_step"], error=str(exc))
    failed = any(r["status"] != "completed" for r in report["runs"])
    report.update(status="range_failure" if failed else "completed", summary=summary(report))
    save_report(root, report)
    show(report)
    if failed:
        raise SystemExit("Some runs exceeded numerical bounds. Check report.json.")


if __name__ == "__main__":
    main()
