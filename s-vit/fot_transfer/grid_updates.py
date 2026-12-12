"""Two training forwards per batched update. Plaintext only, frozen model and head."""
from dataclasses import asdict, dataclass
import json
import math

import torch
import torch.nn.functional as F

from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.core import ZOConfig, direction
from training.model import forward
from .grid_fot import grid_bank, training_stream
from .grid_replay import tensor_hash
from .train import emit


@dataclass(frozen=True)
class Case:
    name: str
    policy: str
    mode: str = "shared"
    blocks: int = 1
    decay: float = 0.


def learning_rate(policy, step, total):
    schedule, value = policy.split("-")
    if not 1 <= step <= total or schedule not in ("fixed", "cosine"):
        raise ValueError("invalid step or policy")
    # The first update uses t=0. The last update still has a positive step size.
    factor = 1. if schedule == "fixed" else .5 * (1 + math.cos(math.pi * (step-1) / total))
    return float(value) * factor


class BatchPromptOps(AccuracyPlainOps):
    """Add a per-image offset at the same patch location as the shared center."""
    offsets = None

    def conv(self, x, spec):
        patches = super().conv(x, spec)
        if self.offsets is None:
            return patches
        extra = self.offsets.reshape(len(x), spec["patches"], spec["dim"])
        return patches + extra.transpose(1, 2).reshape_as(patches)


def sample_directions(mode, cfg, step, count):
    if mode not in ("independent", "orthogonal") or count < 1:
        raise ValueError("invalid sample direction configuration")
    rng = torch.Generator().manual_seed(cfg.seed + step * 1000003 + 17)
    rows = torch.randn(count, cfg.rank, generator=rng, dtype=torch.float64)
    rows[0] = direction(step, cfg)
    if mode == "independent":
        return F.normalize(rows, dim=1)
    if count > cfg.rank:
        raise ValueError("orthogonal directions require batch size <= active rank")
    q, r = torch.linalg.qr(rows.T, mode="reduced")
    return (q * r.diag().sign()).T


@torch.no_grad()
def estimate(spec, ops, matrix, z, x, y, cfg, step, mode, active):
    """Return the active gradient, perturbed CE and largest coefficient."""
    if mode == "shared":
        u = direction(step, cfg)
        def loss(sign):
            value = z.clone()
            value[active] += sign * cfg.sigma * u
            logits = forward(spec, ops, x, matrix @ value.to(matrix.device))
            return F.cross_entropy(logits, y).item()

        plus, minus = loss(1), loss(-1)
        c = cfg.rank * (plus - minus) / (2 * cfg.sigma)
        return c * u, (plus + minus) / 2, abs(c)

    directions = sample_directions(mode, cfg, step, len(y))
    center = matrix @ z.to(matrix.device)
    offsets = cfg.sigma * (directions.to(matrix.device) @ matrix[:, active].T)

    def losses(sign):
        ops.offsets = sign * offsets
        try:
            logits = forward(spec, ops, x, center)
            return F.cross_entropy(logits, y, reduction="none").cpu()
        finally:
            ops.offsets = None

    plus, minus = losses(1), losses(-1)
    coefficients = cfg.rank * (plus - minus) / (2 * cfg.sigma)
    grad = (coefficients[:, None] * directions).mean(0)
    return grad, (plus + minus).mean().item() / 2, coefficients.abs().max().item()


def new_state(rank, blocks):
    values = {key: torch.zeros(rank * blocks, dtype=torch.float64) for key in ("z", "m", "v")}
    return dict(**values, counts=[0] * blocks, samples=0, ce_sum=0., max_abs_c=0., max_grad_norm=0.)


def update(state, cfg, block, grad, lr, decay):
    """Bias correction counts updates of this block. Inactive moments stay unchanged."""
    sl = slice(block * cfg.rank, (block + 1) * cfg.rank)
    state["counts"][block] += 1
    t = state["counts"][block]
    m, v, z = (state[k][sl] for k in ("m", "v", "z"))
    m.copy_(cfg.beta1*m + (1-cfg.beta1)*grad)
    v.copy_(cfg.beta2*v + (1-cfg.beta2)*grad.square())
    mh = m / (1-cfg.beta1**t)
    vh = v / (1-cfg.beta2**t)
    z.copy_((1-lr*decay)*z - lr*mh/(vh.sqrt()+cfg.epsilon))
    if not torch.isfinite(z).all() or z.abs().max() > cfg.z_bound:
        raise ArithmeticError("latent outside numerical contract")


def checkpoint_config(panel, seed, case, matrix):
    return dict(source_sha256=panel.digest, seed=seed, case=asdict(case),
                basis_sha256=tensor_hash(matrix), trainable=matrix.shape[1], active=16)


def restore(root, observations, meta, ops):
    if not observations:
        return new_state(meta["active"], meta["case"]["blocks"]), 0
    last = observations[-1]
    path = root / last["checkpoint"]
    if file_sha256(path) != last["sha256"]:
        raise ValueError("resume snapshot checksum mismatch")
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    state, step = snapshot["state"], last["step"]
    if (snapshot["metadata"] != meta or snapshot["step"] != step or sum(state["counts"]) != step):
        raise ValueError("incompatible continuation")
    for k in ("gelu_out_of_range_calls", "gelu_out_of_range_elements", "gelu_max_abs"):
        setattr(ops, k, last["range_audit"][k])
    return state, step


@torch.no_grad()
def train_one(panel, seed, matrix, case, args, report, save):
    a = panel.a
    root = args.output
    folder = root / str(seed) / case.name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = ZOConfig(rank=16, seed=seed, sigma=a.sigma, lr=learning_rate(case.policy, 1, a.steps),
                   epsilon=a.epsilon).validate()
    if matrix.shape[1] != case.blocks * cfg.rank:
        raise ValueError("basis dimension and block count differ")
    ops = BatchPromptOps(panel.params, panel.allow)
    meta = checkpoint_config(panel, seed, case, matrix)
    observations = report.setdefault("traces", {}).setdefault(str(seed), {}).setdefault(case.name, [])
    state, completed = restore(root, observations, meta, ops)
    batches = training_stream(panel.data, a, seed, completed)
    emit("arm_started", seed=seed, case=asdict(case), completed=completed, total=a.steps)
    for step in range(completed+1, a.steps+1):
        epoch, owner, x, y = next(batches)
        block = (step-1) % case.blocks
        active = slice(block*cfg.rank, (block+1)*cfg.rank)
        report["progress"].update(case=case.name, step=step)
        lr = learning_rate(case.policy, step, a.steps)
        g, ce, peak = estimate(panel.spec, ops, matrix, state["z"], x.to(a.device),
                               y.to(a.device), cfg, step, case.mode, active)
        if not math.isfinite(peak) or peak > cfg.c_bound or not torch.isfinite(g).all():
            raise ArithmeticError(f"{case.mode} coefficient outside contract, max |c|={peak}")
        update(state, cfg, block, g, lr, case.decay)
        state["samples"] += len(y)
        state["ce_sum"] += len(y)*ce
        state["max_abs_c"] = max(peak, state["max_abs_c"])
        state["max_grad_norm"] = max(g.norm().item(), state["max_grad_norm"])
        if step % args.log_every == 0 or step == a.steps:
            save()
            emit("training_progress", seed=seed, case=case.name, step=step, owner=owner,
                 queries=step*2, block=block, lr=lr, mean_perturbed_ce=state["ce_sum"]/state["samples"])
        if step % a.eval_every_steps and step != a.steps:
            continue
        prompt = matrix @ state["z"].to(a.device)
        val = panel.evaluate(ops, prompt, step)
        path = folder / f"step-{step:06d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(step=step, metadata=meta, state=state, validation=val), tmp)
        tmp.replace(path)
        row = dict(step=step, epoch=epoch, lr=lr, queries=2*step, samples=state["samples"],
                   mean_perturbed_ce=state["ce_sum"]/state["samples"], max_abs_c=state["max_abs_c"],
                   max_grad_norm=state["max_grad_norm"], block_updates=state["counts"].copy(),
                   prompt_rms=prompt.square().mean().sqrt().item(), validation=val,
                   range_audit=ops.range_report(), checkpoint=str(path.relative_to(root)), sha256=file_sha256(path))
        observations.append(row)
        save()
        emit("step_evaluation", seed=seed, case=case.name, step=step, queries=2*step,
             prompt_rms=row["prompt_rms"], block_updates=row["block_updates"], validation=val)
    return dict(**observations[-1], case=asdict(case), new_train_queries=2*a.steps,
                evaluation_queries=sum(r["validation"]["batch_queries"] for r in observations))


def control_result(panel, run, args):
    if args.policy == "fixed-0.03":
        trace = run["observations"]
        row = trace[-1]
        panel.load_z(run, row)
        source = panel.root
    else:
        source = args.output.parent / "lr"
        previous = json.loads((source / "report.json").read_text())
        if (previous["stage"] != "lr" or previous["status"] != "completed"
                or previous["source_sha256"] != panel.digest):
            raise ValueError("selected policy requires the matching completed lr study")
        row = previous["runs"][run["name"]][str(run["seed"])][args.policy]
        trace = previous["traces"][str(run["seed"])][args.policy]
        if row["step"] != panel.a.steps or file_sha256(source / row["checkpoint"]) != row["sha256"]:
            raise ValueError("selected control is incomplete or changed")
    return {**row, "reused_from": str(source.resolve()), "new_train_queries": 0, "evaluation_queries": 0}, trace


def train_cases(panel, run, matrix, args, report, rows, save, policies):
    seed, policy = run["seed"], args.policy
    if policy not in rows:
        rows[policy], trace = control_result(panel, run, args)
        report.setdefault("traces", {}).setdefault(str(seed), {})[policy] = trace
        save()
    if args.stage == "lr":
        cases = [Case(p, p) for p in policies[1:]]
    elif args.stage == "directions":
        if panel.a.batch_size > 16:
            raise ValueError("orthogonal directions require batch size <= 16")
        cases = [Case(mode, policy, mode=mode) for mode in ("independent", "orthogonal")]
    elif args.stage == "blocks":
        cases = [Case("cyclic-64", policy, blocks=4)]
        bank = grid_bank(panel.spec, seed).to(panel.a.device)
        if not torch.equal(bank[:, :16], matrix):
            raise ValueError("basis mismatch between block and control")
        matrix = bank
    elif args.stage == "decay":
        cases = [Case(f"decay-{wd}", policy, decay=wd) for wd in (.01, .1)]
    else:
        raise ValueError("unknown experiment")
    for case in cases:
        if case.name in rows or any(f["seed"] == seed and f["case"] == case.name for f in report["failures"]):
            continue
        try:
            rows[case.name] = train_one(panel, seed, matrix, case, args, report, save)
        except ArithmeticError as exc:
            failure = dict(seed=seed, case=case.name, step=report["progress"]["step"], error=str(exc))
            report["failures"].append(failure)
            emit("range_failure", **failure)
        save()
