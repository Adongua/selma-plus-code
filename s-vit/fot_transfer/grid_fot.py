"""Paired CIFAR-10 plaintext ablation of the public basis in two-query FoT."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.core import PlainAdam, ZOConfig, basis, direction
from training.model import forward
from .common import install_head, load_data, load_head, source_model
from .data import CifarData, balanced_subset
from .epoch_compare import epoch_batches
from .grid_fot_report import ARMS, FORMAT, show, summarize
from .train import emit


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "splits", "checkpoint", "fixed-student", "mpcvit-root", "head", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[20261107, 20261108, 20261109])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--eval-every-steps", type=int, default=300)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sigma", type=float, default=.1)
    p.add_argument("--lr", type=float, default=.03)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--label", default="cifar10")
    p.add_argument("--resume", action="store_true", help="continue the same panel from saved evaluations")
    a = p.parse_args(argv)
    if min(a.steps, a.batch_size, a.eval_batch_size, a.val_samples,
           a.eval_every_steps, a.log_every, a.threads) < 1:
        p.error("counts must be positive")
    if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        p.error("expected distinct nonnegative seeds")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    ZOConfig(sigma=a.sigma, lr=a.lr, epsilon=a.epsilon).validate()
    return a


def grid_bank(spec, seed):
    """Match the exploratory 64-column bank. The two grid arms share a prefix."""
    rng = torch.Generator().manual_seed(seed + 101)
    raw = torch.randn(64, spec["dim"], 4, 4, generator=rng, dtype=torch.float64)
    up = F.interpolate(raw, size=tuple(spec["grid"]), mode="bilinear", align_corners=False)
    # Patch-major order matches training.model.forward, including channel order.
    matrix = up.permute(0, 2, 3, 1).reshape(64, -1).T
    return torch.linalg.qr(matrix, mode="reduced").Q


def training_stream(data, a, seed, completed):
    """Replay only the current epoch's prefix when resuming a deterministic run."""
    per_epoch = sum(math.ceil(len(data[f"party-{i}"]) / a.batch_size) for i in range(3))
    epoch, offset = divmod(completed, per_epoch)
    while True:
        epoch += 1
        batches = epoch_batches(data, epoch, a.batch_size, seed)
        for owner, x, y in itertools.islice(batches, offset, None):
            yield epoch, owner, x, y
        offset = 0


@torch.no_grad()
def two_queries(spec, ops, matrix, opt, x, y):
    cfg = opt.config
    u = direction(opt.step + 1, cfg)
    # Both forwards use the same examples and center. Only one scalar is needed.
    def loss(z):
        # Keep the public basis and optimizer in double, including for FP32 students.
        logits = forward(spec, ops, x, (matrix @ z.to(matrix.device)).to(x.dtype))
        return F.cross_entropy(logits, y).item()

    plus = loss(opt.z + cfg.sigma * u)
    minus = loss(opt.z - cfg.sigma * u)
    return plus, minus, u


@torch.no_grad()
def evaluate(spec, ops, validation, a, prompt, step, reference=None):
    losses, hits = [], []
    for i, (x, y) in enumerate(validation.chunks(a.eval_batch_size), 1):
        logits = forward(spec, ops, x.to(a.device), prompt).cpu()
        losses.append(F.cross_entropy(logits, y, reduction="none"))
        hits.append(logits.argmax(1).eq(y))
        if i % 50 == 0:
            emit("validation_progress", step=step, samples=min(i*a.eval_batch_size, len(validation)),
                 total=len(validation))
    correct = torch.cat(hits)
    metrics = dict(samples=len(correct), correct=int(correct.sum()),
                   top1=correct.double().mean().item(), loss=torch.cat(losses).mean().item(),
                   batch_queries=len(hits))
    if reference is not None:
        metrics.update(correct_to_wrong=int((reference & ~correct).sum()),
                       wrong_to_correct=int((~reference & correct).sum()))
    return metrics, correct


def save_report(root, report):
    tmp = root / "pending.json"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(root / "report.json")


def restore(root, run, opt, ops):
    if not run["observations"]:
        return
    row = run["observations"][-1]
    path = root / row["checkpoint"]
    if file_sha256(path) != row["sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved = state["adam"]
    if (state["basis_sha256"] != run["basis_sha256"] or saved["step"] != row["step"]
            or saved["config"] != opt.state()["config"]):
        raise ValueError("incompatible basis or Adam state")
    opt.z, opt.m, opt.v, opt.step = saved["z"], saved["m"], saved["v"], saved["step"]
    for key in ("gelu_out_of_range_calls", "gelu_out_of_range_elements", "gelu_max_abs"):
        setattr(ops, key, row["range_audit"][key])


def train_arm(a, report, run, spec, params, data, validation, ref, matrix):
    root = Path(a.output)
    seed, rank = run["seed"], run["rank"]
    cfg = ZOConfig(rank=rank, seed=seed, sigma=a.sigma, lr=a.lr, epsilon=a.epsilon)
    opt = PlainAdam(cfg)
    ops = AccuracyPlainOps(params, report["allow_gelu_out_of_range"])
    restore(root, run, opt, ops)
    stats = dict(samples=0, perturbed_ce_sum=0., abs_delta_sum=0., max_abs_c=0., max_abs_z=0.)
    if opt.step:
        stats.update(run["observations"][-1]["cumulative"])
    name = run["name"]
    folder = root / str(seed) / name
    folder.mkdir(parents=True, exist_ok=True)
    emit("arm_started", seed=seed, method=name, completed=opt.step, target=a.steps)
    run["attempted_step"] = opt.step
    batches = training_stream(data, a, seed, opt.step)
    for step in range(opt.step + 1, a.steps + 1):
        epoch, owner, x, y = next(batches)
        run["attempted_step"] = step
        plus, minus, u = two_queries(spec, ops, matrix, opt, x.to(a.device), y.to(a.device))
        delta = plus - minus
        coefficient = rank * delta / (2 * cfg.sigma)
        try:
            opt.update(delta, u)
        except ArithmeticError as exc:
            raise ArithmeticError(f"{exc}, c={coefficient}, |z|max={opt.z.abs().max().item()}") from exc
        stats["samples"] += len(y)
        stats["perturbed_ce_sum"] += len(y) * (plus + minus) / 2
        stats["abs_delta_sum"] += abs(delta)
        stats["max_abs_c"] = max(stats["max_abs_c"], abs(coefficient))
        stats["max_abs_z"] = max(stats["max_abs_z"], opt.z.abs().max().item())
        if step % a.log_every == 0 or step == a.steps:
            save_report(root, report)
            emit("training_progress", seed=seed, method=name, step=step, epoch=epoch,
                 owner=owner, queries=2*step, samples=stats["samples"],
                 mean_perturbed_ce=stats["perturbed_ce_sum"]/stats["samples"],
                 max_abs_c=stats["max_abs_c"])
        if step % a.eval_every_steps and step != a.steps:
            continue
        prompt = matrix @ opt.z.to(a.device)
        val, _ = evaluate(spec, ops, validation, a, prompt, step, ref)
        path = folder / f"step-{step:06d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(format=FORMAT, seed=seed, method=name, hashes=report["hashes"],
                        basis_sha256=run["basis_sha256"], adam=opt.state(), validation=val), tmp)
        tmp.replace(path)
        row = dict(step=step, epoch=epoch, queries=2*step, training_samples=stats["samples"],
                   mean_perturbed_ce=stats["perturbed_ce_sum"]/stats["samples"],
                   mean_abs_delta=stats["abs_delta_sum"]/step, max_abs_c=stats["max_abs_c"],
                   prompt_rms=prompt.square().mean().sqrt().item(), cumulative=stats.copy(),
                   validation=val, range_audit=ops.range_report(),
                   checkpoint=str(path.relative_to(root)), sha256=file_sha256(path))
        run["observations"].append(row)
        if step == a.steps:
            run["status"] = "completed"
        save_report(root, report)
        emit("step_evaluation", seed=seed, method=name, step=step, queries=2*step,
             validation=val, prompt_rms=row["prompt_rms"], max_abs_c=row["max_abs_c"])


def write_results(root, report):
    report["summary"] = summarize(report)
    failed = any(r["status"] != "completed" for r in report["runs"])
    report["status"] = "range_failure" if failed else "completed"
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "method", "step", "train_queries", "train_samples",
                         "mean_perturbed_ce", "val_ce", "val_top1", "correct_to_wrong",
                         "wrong_to_correct", "prompt_rms", "max_abs_c", "gelu_out_of_range_calls"))
        for run in report["runs"]:
            for row in run["observations"]:
                val = row["validation"]
                writer.writerow((run["seed"], run["name"], row["step"], row["queries"],
                                 row["training_samples"], row["mean_perturbed_ce"],
                                 val["loss"], val["top1"], val["correct_to_wrong"],
                                 val["wrong_to_correct"], row["prompt_rms"], row["max_abs_c"],
                                 row["range_audit"]["gelu_out_of_range_calls"]))
    save_report(root, report)
    emit("panel_finished", status=report["status"], report=str(root / "report.json"),
         initial=report["initial_validation"])
    show(report)
    if failed:
        raise SystemExit("Some arms hit a numerical limit. See report.json for failed seeds and steps.")


@torch.no_grad()
def main(argv=None):
    a = arguments(argv)
    root = Path(a.output)
    if root.exists() and not a.resume:
        raise FileExistsError("choose a new output directory or pass --resume")
    torch.set_num_threads(a.threads)
    emit("loading", label=a.label, seeds=a.seeds, train_batch_queries_per_arm=2*a.steps)
    archive, split, data = load_data(a.archive, a.splits, include_test=False)
    head = load_head(a, split)
    spec, params = install_head(*source_model(a), head)
    params = {k: v.detach().to(a.device) for k, v in params.items()}
    ids = balanced_subset(data["val"].indices, archive["train"][1], a.val_samples)
    validation = CifarData(archive, "train", ids)
    size = spec["patches"] * spec["dim"]
    hashes = {key: file_sha256(getattr(a, key)) for key in ("splits", "head", "fixed_student", "checkpoint")}
    hashes["archive"] = archive["archive_sha256"]
    hashes["validation_ids"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    options = {k: v for k, v in vars(a).items() if k not in ("resume", "log_every")}
    if a.resume:
        report = json.loads((root / "report.json").read_text())
        if report["format"] != FORMAT or report["hashes"] != hashes or report["options"] != options:
            raise ValueError("resume requires identical panel settings, weights and data")
    else:
        root.mkdir(parents=True, mode=0o700)
        report = dict(format=FORMAT, options=options, hashes=hashes, status="running", runs=[],
                      allow_gelu_out_of_range=bool(head["allow_plaintext_gelu_out_of_range"]),
                      scope="Plaintext validation only. Training queries exclude all evaluations.")
        save_report(root, report)
    ops = AccuracyPlainOps(params, report["allow_gelu_out_of_range"])
    initial, ref = evaluate(spec, ops, validation, a, torch.zeros(size, dtype=torch.float64, device=a.device), 0)
    ref_hash = hashlib.sha256(ref.numpy().tobytes()).hexdigest()
    if "initial_validation" in report and report["reference_sha256"] != ref_hash:
        raise ValueError("unprompted predictions changed on resume")
    report.update(initial_validation=initial, reference_sha256=ref_hash, initial_range_audit=ops.range_report())
    save_report(root, report)
    emit("no_prompt", **initial)
    for seed in a.seeds:
        bank = grid_bank(spec, seed)
        for kind, rank in ARMS:
            name = f"{kind}-r{rank}"
            matrix = basis(size, ZOConfig(rank=rank, seed=seed)) if kind == "random" else bank[:, :rank]
            digest = hashlib.sha256(matrix.contiguous().numpy().tobytes()).hexdigest()
            run = next((r for r in report["runs"] if (r["seed"], r["name"]) == (seed, name)), None)
            if run is None:
                run = dict(seed=seed, name=name, rank=rank, basis_sha256=digest, status="running", observations=[])
                report["runs"].append(run)
                save_report(root, report)
            if run["basis_sha256"] != digest:
                raise ValueError("public basis changed on resume")
            if run["status"] != "running":
                continue
            try:
                train_arm(a, report, run, spec, params, data, validation, ref, matrix.to(a.device))
            except ArithmeticError as exc:
                run.update(status="range_failure", error=str(exc))
                save_report(root, report)
                emit("range_failure", seed=seed, method=name, step=run["attempted_step"], error=str(exc))
    write_results(root, report)


if __name__ == "__main__":
    main()
