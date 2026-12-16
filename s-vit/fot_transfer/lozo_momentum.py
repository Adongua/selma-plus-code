"""Window-local EMA on LOZO factors, with optional lookahead probes."""
import math

import torch


def factor_shape(p, rank):
    return (p.shape[0], rank) if p.ndim >= 2 else tuple(p.shape)


def _move(params, factors, bases, scale):
    """Lift each matrix only for the current operation. Vectors keep their shape."""
    result = {}
    for key, p in params.items():
        direction = factors[key]
        if key in bases:
            direction = (direction @ bases[key].T).reshape_as(p)
        result[key] = torch.add(p, direction, alpha=-scale)
    return result


def _norm(tensors):
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t) for t in tensors]))


class LowRankMomentum:
    """Persist M only. The seeded sampler reconstructs V on a restart."""

    def __init__(self, optimizer, beta):
        if optimizer not in ("momentum", "nesterov") or not 0 <= beta < 1:
            raise ValueError("invalid LOZO momentum configuration")
        self.lookahead = optimizer == "nesterov"
        self.beta = beta
        self.step = 0
        self.refresh = None
        self.buffers = {}

    def probe_center(self, params, sampler, step, lr):
        if step != self.step + 1:
            raise ValueError("nonconsecutive LOZO momentum step")
        if self.lookahead and self.refresh == sampler.refresh and self.beta:
            return _move(params, self.buffers, sampler.bases, lr*self.beta)
        return params

    def apply(self, params, sampler, step, lr, coefficient, factors, direction):
        # Reset vectors as well as matrices at each refresh. Never use a previous
        # basis' coordinates for either the probes or the actual weight update.
        scale = (1-self.beta)*coefficient
        if self.refresh == sampler.refresh:
            buffers = {k: torch.add(self.buffers[k]*self.beta, u, alpha=scale)
                       for k, u in factors.items()}
        else:
            buffers = {k: u*scale for k, u in factors.items()}
        updated = _move(params, buffers, sampler.bases, lr)
        # Measure the applied step (including rounding) and the corresponding
        # unsmoothed direction at this probe center, without another forward.
        actual, raw, state = torch.stack((
            _norm(updated[k]-p for k, p in params.items()),
            _norm(direction.values()) * abs(lr*coefficient),
            _norm(buffers.values()),
        )).tolist()
        if not all(map(math.isfinite, (actual, raw, state))):
            raise ArithmeticError("nonfinite LOZO update or momentum")
        self.step, self.refresh, self.buffers = step, sampler.refresh, buffers
        self.update_l2, self.raw_update_l2 = actual, raw
        return updated

    def state_dict(self):
        return dict(step=self.step, refresh=self.refresh,
                    buffers={k: v.cpu() for k, v in self.buffers.items()})

    def restore(self, saved, params, sampler, step):
        if (not isinstance(saved, dict) or saved.get("step") != step
                or saved.get("refresh") != sampler.refresh_step(step)
                or not isinstance(saved.get("buffers"), dict)
                or saved["buffers"].keys() != params.keys()):
            raise ValueError("incompatible LOZO momentum checkpoint")
        buffers = {}
        for key, p in params.items():
            value = saved["buffers"][key]
            if (not torch.is_tensor(value) or value.shape != factor_shape(p, sampler.rank)
                    or value.dtype != p.dtype or not torch.isfinite(value).all()):
                raise ValueError(f"invalid momentum buffer for {key}")
            buffers[key] = value.to(p.device)
        self.step, self.refresh, self.buffers = step, saved["refresh"], buffers
