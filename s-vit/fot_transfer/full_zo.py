"""One-direction, two-query plaintext SGD on all exposed ViTLite parameters."""
import hashlib
import math

import torch
import torch.nn.functional as F

from training.model import forward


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

    @torch.no_grad()
    def sample(self, params, step):
        if step < 1:
            raise ValueError("steps start at one")
        # Match the upstream refresh schedule: first step, then exact multiples.
        index = max(1, step // self.interval * self.interval)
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
            if key in self.bases:
                basis = self.bases[key]
                z = z @ basis.T if self.method == "lozo" else basis @ z
            result[key] = z.reshape_as(p)
        return result


@torch.no_grad()
def update(spec, ops, x, y, zero_prompt, sampler, step, sigma, lr):
    """On failure leave the unperturbed model intact. No RNG replay within a step."""
    if not (0 < sigma < math.inf and 0 < lr < math.inf):
        raise ValueError("sigma and lr must be finite and positive")
    center = ops.params
    z = sampler.sample(center, step)

    def shifted(scale):
        return {key: torch.add(p, z[key], alpha=scale) for key, p in center.items()}

    try:
        ops.params = shifted(sigma)
        plus = F.cross_entropy(forward(spec, ops, x, zero_prompt), y)
        ops.params = shifted(-sigma)
        minus = F.cross_entropy(forward(spec, ops, x, zero_prompt), y)
    finally:
        ops.params = center

    plus, minus = torch.stack((plus, minus)).tolist()
    # The reference LOZO uses the same 1/r scalar on matrices and vectors.
    divisor = sampler.rank if sampler.method == "lozo" else 1
    coefficient = (plus - minus) / (2 * sigma * divisor)
    if not math.isfinite(coefficient):
        raise ArithmeticError("nonfinite ZO coefficient")
    new_params = shifted(-lr * coefficient)
    if not torch.isfinite(torch.stack([p.abs().amax() for p in new_params.values()])).all():
        raise ArithmeticError("nonfinite updated model")
    ops.params = new_params
    return plus, minus, coefficient
