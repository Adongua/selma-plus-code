"""Read a completed grid panel without changing its inputs or reading test data."""
import hashlib
import json
import math
from argparse import Namespace
from pathlib import Path

import torch
from fot_image.plaintext_ops import AccuracyPlainOps
from hattention.student_checkpoint import file_sha256
from training.core import ZOConfig, basis
from . import grid_fot as base
from .train import emit


def tensor_hash(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def check_replay(actual, saved):
    if (actual["samples"] != saved["samples"] or actual["correct"] != saved["correct"]
            or not math.isclose(actual["loss"], saved["loss"], rel_tol=0., abs_tol=1e-8)):
        raise ValueError(f"validation replay mismatch: {actual} vs {saved}")


class Panel:
    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "report.json"
        self.digest = file_sha256(path)
        self.report = r = json.loads(path.read_text())
        if r["format"] != base.FORMAT or r["status"] != "completed":
            raise ValueError("expected a completed original grid panel")
        self.a = a = Namespace(**r["options"])
        torch.set_num_threads(a.threads)
        if a.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("original panel needs CUDA")
        emit("loading_panel", panel=str(root), label=a.label, steps=a.steps, seeds=a.seeds)
        archive, split, self.data = base.load_data(a.archive, a.splits, include_test=False)
        ids = base.balanced_subset(self.data["val"].indices, archive["train"][1], a.val_samples)
        self.validation = base.CifarData(archive, "train", ids)
        hashes = {k: file_sha256(getattr(a, k)) for k in ("splits", "head", "fixed_student", "checkpoint")}
        hashes.update(archive=archive["archive_sha256"],
                      validation_ids=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        if hashes != r["hashes"]:
            raise ValueError("data, validation IDs or weights changed")
        head = base.load_head(a, split)
        self.allow = bool(head["allow_plaintext_gelu_out_of_range"])
        if self.allow != r["allow_gelu_out_of_range"]:
            raise ValueError("changed GeLU policy")
        self.spec, params = base.install_head(*base.source_model(a), head)
        self.params = {k: v.detach().to(a.device) for k, v in params.items()}
        self.size = self.spec["patches"] * self.spec["dim"]
        ops = AccuracyPlainOps(self.params, self.allow)
        zero = torch.zeros(self.size, device=a.device, dtype=torch.float64)
        self.initial, self.ref = base.evaluate(self.spec, ops, self.validation, a, zero, 0)
        check_replay(self.initial, r["initial_validation"])
        if tensor_hash(self.ref) != r["reference_sha256"]:
            raise ValueError("unprompted validation hits changed")
        self.initial_audit = ops.range_report()
        emit("no_prompt_verified", **self.initial)

    def basis_for(self, method, seed):
        runs = [run for run in self.report["runs"] if (run["name"], run["seed"]) == (method, seed)]
        if len(runs) != 1 or runs[0]["status"] != "completed":
            raise ValueError(f"missing completed {method} seed {seed}")
        run = runs[0]
        rank = run["rank"]
        if run["observations"][-1]["step"] != self.a.steps or rank != 16:
            raise ValueError("expected the fixed final step and a 16-dimensional arm")
        if method == "grid-r16":
            matrix = base.grid_bank(self.spec, seed)[:, :rank]
        elif method == "random-r16":
            matrix = basis(self.size, ZOConfig(rank=rank, seed=seed))
        else:
            raise ValueError("unknown basis")
        if tensor_hash(matrix) != run["basis_sha256"]:
            raise ValueError("public basis changed")
        return run, matrix.to(self.a.device)

    def load_z(self, run, row):
        path = self.root / row["checkpoint"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError("source snapshot checksum mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["format"] != base.FORMAT or state["method"] != run["name"]
                or state["seed"] != run["seed"] or state["hashes"] != self.report["hashes"]
                or state["basis_sha256"] != run["basis_sha256"]
                or state["adam"]["step"] != row["step"] or state["validation"] != row["validation"]):
            raise ValueError("wrong snapshot for this run")
        z = state["adam"]["z"]
        if (z.shape != (run["rank"],) or not torch.isfinite(z).all() or z.norm() == 0
                or not math.isclose(z.norm().item()/math.sqrt(self.size), row["prompt_rms"], rel_tol=1e-8)):
            raise ValueError("invalid latent or inconsistent prompt RMS")
        return z

    def evaluate(self, ops, prompt, step):
        return base.evaluate(self.spec, ops, self.validation, self.a, prompt, step, self.ref)[0]


def scale_cases(panel, run, matrix):
    """Keep the final direction fixed. Match each seed's own first evaluation RMS."""
    first, last = run["observations"][0], run["observations"][-1]
    if first["step"] == last["step"]:
        raise ValueError("need at least two observations for the early RMS control")
    early, final = panel.load_z(run, first), panel.load_z(run, last)
    ratio = (early.norm() / final.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(early, final, dim=0).item()
    yield "early", dict(step=first["step"], prompt_rms=first["prompt_rms"],
                        validation=first["validation"], reused=True, evaluation_queries=0)
    prompt = matrix @ final.to(panel.a.device)
    for label, scale in (("1.00", 1.), ("0.25", .25), ("0.50", .5), ("0.75", .75), ("early-rms", ratio)):
        yield label, (prompt * scale, scale, cosine, last)


@torch.no_grad()
def replay(panel, run, matrix, rows, save):
    for label, item in scale_cases(panel, run, matrix):
        if label in rows:
            continue
        if label == "early":
            rows[label] = item
            continue
        prompt, scale, cosine, last = item
        ops = AccuracyPlainOps(panel.params, panel.allow)
        val = panel.evaluate(ops, prompt, last["step"])
        if label == "1.00":
            check_replay(val, last["validation"])
            for key in ("correct_to_wrong", "wrong_to_correct"):
                if val[key] != last["validation"][key]:
                    raise ValueError("correctness flips changed")
        rows[label] = dict(step=last["step"], scale=scale, cosine_to_early=cosine,
                           prompt_rms=prompt.square().mean().sqrt().item(), validation=val,
                           range_audit=ops.range_report(), evaluation_queries=val["batch_queries"])
        save()
        emit("scale_validation", method=run["name"], seed=run["seed"], case=label,
             scale=scale, cosine_to_early=cosine, validation=val)
