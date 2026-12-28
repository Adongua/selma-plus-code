"""One-direction, two-query plaintext SGD on all exposed ViTLite parameters."""
import hashlib
import math

import torch
import torch.nn.functional as F

from training.model import classify, forward, forward_blocks, forward_prefix


METHODS = ("mezo", "lozo", "subspace-mezo")


class Directions:
    """Regenerate a projection from its refresh step, including after resume."""

    def __init__(self, method, seed, rank, interval):
        if method not in METHODS or rank < 1 or interval < 1:
            raise ValueError("invalid method, rank or refresh interval")
        self.method, self.seed = method, seed
        self.rank, self.interval = rank, interval
        self.refresh = None
        self.bases = {}

    def _rng(self, device, stream, index):
        key = f"full-zo-v1/{self.seed}/{self.method}/{stream}/{index}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        return torch.Generator(device=device).manual_seed(seed)

    def _refresh(self, params, index):
        rng = self._rng(next(iter(params.values())).device, "basis", index)
        bases = {}
        for key, p in params.items():
            if p.ndim < 2:
                continue
            m, n = p.shape[0], p.numel() // p.shape[0]
            if self.method == "lozo":
                bases[key] = torch.randn(n, self.rank, generator=rng, device=p.device, dtype=p.dtype)
            else:
                raw = torch.randn(m, min(m, self.rank), generator=rng, device=p.device, dtype=p.dtype)
                q, r = torch.linalg.qr(raw, mode="reduced")
                bases[key] = q * torch.where(r.diagonal() < 0, -1., 1.)
        self.bases, self.refresh = bases, index

    def refresh_step(self, step):
        if step < 1:
            raise ValueError("steps start at one")
        # Match the upstream refresh schedule: first step, then exact multiples.
        return max(1, step // self.interval * self.interval)

    @torch.no_grad()
    def sample(self, params, step, active=None, *, factors=None):
        index = self.refresh_step(step)
        if self.method != "mezo" and self.refresh != index:
            self._refresh(params, index)
        rng = self._rng(next(iter(params.values())).device, "direction", step)
        result = {}
        for key, p in params.items():
            if self.method == "mezo" or p.ndim < 2:
                shape = p.shape
            elif self.method == "lozo":
                shape = (p.shape[0], self.rank)
            else:
                shape = (self.bases[key].shape[1], p.numel() // p.shape[0])
            z = torch.randn(shape, generator=rng, device=p.device, dtype=p.dtype)
            # Advance the original random stream even for a frozen parameter. Shared
            # tensors then get the exact same direction as in the full-model control.
            if active is not None and key not in active:
                continue
            if factors is not None:
                # Keep the exact draw before lifting, without consuming more RNG.
                factors[key] = z
            if key in self.bases:
                basis = self.bases[key]
                z = z @ basis.T if self.method == "lozo" else basis @ z
            result[key] = z.reshape_as(p)
        return result


@torch.no_grad()
def update(spec, ops, x, y, zero_prompt, sampler, step, sigma, lr, *, phase=None, momentum=None,
           head_lr=None):
    """On failure leave the unperturbed model intact. No RNG replay within a step."""
    if not (0 < sigma < math.inf and 0 < lr < math.inf):
        raise ValueError("sigma and lr must be finite and positive")
    original = center = ops.params
    if head_lr is not None and (not 0 < head_lr < math.inf or sampler.method != "mezo"
                                or phase is not None or momentum is not None):
        raise ValueError("a separate positive head lr requires full-model MeZO")
    if momentum is not None and (phase is not None or sampler.method != "lozo"):
        raise ValueError("low-rank momentum requires full-model LOZO")
    if phase is None:
        if momentum is None:
            z = sampler.sample(center, step)
        else:
            factors = {}
            z = sampler.sample(original, step, factors=factors)
            center = momentum.probe_center(original, sampler, step, lr)
            if momentum.guided:
                z, factors = momentum.guide(sampler, z, factors)
        def logits():
            return forward(spec, ops, x, zero_prompt)
    else:
        start = phase["start"]
        active = set(phase["keys"])
        depth = len(spec["blocks"])
        if not active or not active <= center.keys() or any(
                not k.startswith(("head.", "norm.")) and
                not (k.startswith("b") and start <= int(k.split(".")[0][1:]) < depth)
                for k in active):
            raise ValueError("active parameters must belong to the uncached suffix")
        z = sampler.sample(center, step, active)
        # Valid for the two probes of this batch only. Never persist activations.
        hidden = forward_prefix(spec, ops, x, zero_prompt, start)
        def logits():
            return classify(spec, ops, forward_blocks(spec, ops, hidden, start, depth))

    def shifted(scale, head_scale=None):
        result = center.copy()
        for key, direction in z.items():
            alpha = head_scale if head_scale is not None and key.startswith("head.") else scale
            result[key] = torch.add(center[key], direction, alpha=alpha)
        return result

    try:
        ops.params = shifted(sigma)
        plus = F.cross_entropy(logits(), y)
        ops.params = shifted(-sigma)
        minus = F.cross_entropy(logits(), y)
    finally:
        ops.params = original

    plus, minus = torch.stack((plus, minus)).tolist()
    # The reference LOZO uses the same 1/r scalar on matrices and vectors.
    divisor = sampler.rank if sampler.method == "lozo" else 1
    coefficient = (plus - minus) / (2 * sigma * divisor)
    if not math.isfinite(coefficient):
        raise ArithmeticError("nonfinite ZO coefficient")
    if momentum is not None:
        ops.params = momentum.apply(original, sampler, step, lr, coefficient, factors, z)
    else:
        # Both probes always use the same sigma. Separate rates only affect the update.
        new_params = shifted(-lr * coefficient, None if head_lr is None else -head_lr * coefficient)
        if not torch.isfinite(torch.stack([new_params[k].abs().amax() for k in z])).all():
            raise ArithmeticError("nonfinite updated model")
        ops.params = new_params
    return plus, minus, coefficient
