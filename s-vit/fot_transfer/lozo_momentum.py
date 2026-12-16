"""Window-local LOZO history for smoothed updates, lookahead or guided probes."""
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

    def __init__(self, optimizer, beta, *, alpha=None):
        if optimizer not in ("momentum", "nesterov", "guided") or not 0 <= beta < 1:
            raise ValueError("invalid LOZO momentum configuration")
        self.guided = optimizer == "guided"
        if self.guided != (alpha is not None) or (self.guided and not 0 <= alpha < 1):
            raise ValueError("guided LOZO requires 0 <= alpha < 1")
        self.alpha = alpha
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

    def guide(self, sampler, random, factors):
        """Match the frozen diagnostic in weight space, then mix U with the same scalars."""
        self.used_history = False
        if self.refresh != sampler.refresh or self.alpha == 0:
            return random, factors
        history = {k: (m @ sampler.bases[k].T).reshape_as(random[k]) if k in sampler.bases else m
                   for k, m in self.buffers.items()}
        length, past = torch.stack((_norm(random.values()), _norm(history.values()))).tolist()
        if not 0 < length < math.inf or not math.isfinite(past):
            raise ArithmeticError("invalid LOZO guidance norm")
        if past == 0:
            return random, factors
        ratio = length/past
        weight = math.sqrt(1-self.alpha**2)
        mixed = {k: z*weight + self.alpha*(history[k]*ratio) for k, z in random.items()}
        norm = _norm(mixed.values()).item()
        if not 0 < norm < math.inf:
            raise ArithmeticError("invalid mixed LOZO direction")
        scale = length/norm
        # U and M share the current V. Keep the matching low-rank factor for
        # the next step, without projecting the dense update back through V.
        low = {k: (u*weight + self.alpha*(self.buffers[k]*ratio))*scale for k, u in factors.items()}
        self.used_history = True
        return {k: v*scale for k, v in mixed.items()}, low

    def apply(self, params, sampler, step, lr, coefficient, factors, direction):
        # Reset vectors as well as matrices at each refresh. Never use a previous
        # basis' coordinates for either the probes or the actual weight update.
        scale = (1-self.beta)*coefficient
        if self.refresh == sampler.refresh:
            buffers = {k: torch.add(self.buffers[k]*self.beta, u, alpha=scale)
                       for k, u in factors.items()}
        else:
            buffers = {k: u*scale for k, u in factors.items()}
        if self.guided:
            # History steers the probe only. Apply the measured LOZO step once.
            updated = {k: torch.add(p, direction[k], alpha=-lr*coefficient) for k, p in params.items()}
        else:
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
