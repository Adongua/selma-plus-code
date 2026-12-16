"""Run both LOZO paths on the same small CPU classifier. No dataset needed."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from . import full_zo


class LinearProbe(torch.nn.Linear):
    def forward(self, x, y):
        self.probes.append(self.weight.detach().clone())
        return F.cross_entropy(super().forward(x), y)


def upstream_optimizer():
    path = Path(__file__).resolve().parents[2] / "ZO-Muon/vit/zo_optimizer.py"
    spec = importlib.util.spec_from_file_location("upstream_zo_optimizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LOZOOptimizer


def errors(before, probes, restored, after, sigma, lr, c):
    plus, minus = probes
    z = (plus-before)/sigma
    relative = ((restored-after)/(lr*c)-z).norm()/z.norm() if c else float("inf")
    return (float(((plus+minus)/2-before).abs().max()),
            float((restored-before).abs().max()), float(relative))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    np.random.seed(7)
    torch.manual_seed(7)
    net = LinearProbe(8, 3).double()
    cfg = SimpleNamespace(zo_eps=.002, rank_r=4, step_interval=100, learning_rate=1e-6, weight_decay=0)
    vendor = upstream_optimizer()(net, cfg)
    ops = SimpleNamespace(params={k: p.detach().clone() for k, p in net.named_parameters()})
    sampler = full_zo.Directions("lozo", 7, cfg.rank_r, cfg.step_interval)
    x, y = torch.randn(4, 8, dtype=torch.float64), torch.tensor([0, 1, 2, 0])
    probes = []

    def linear(_, current, batch, prompt):
        probes.append(current.params["weight"].clone())
        return F.linear(batch, **current.params)

    print("implementation step  max_center_error  max_restoration_error  relative_direction_error")
    with patch.object(full_zo, "forward", linear):
        for step in range(1, 102):
            net.probes = []
            original = net.weight.clone()
            vendor.zo_step(x, y)
            restored = net.weight.clone()
            vendor.zo_update()
            upstream = errors(original, net.probes, restored, net.weight,
                              cfg.zo_eps, cfg.learning_rate, vendor.projected_grad)
            probes.clear()
            center = ops.params["weight"]
            original = center.clone()
            _, _, c = full_zo.update({}, ops, x, y, None, sampler, step, cfg.zo_eps, cfg.learning_rate)
            # full_zo.update creates new tensors from the center. No in-place reset is needed.
            local = errors(original, probes, center, ops.params["weight"], cfg.zo_eps, cfg.learning_rate, c)
            if step in (1, 2, 99, 100, 101):
                for name, result in (("ZO-Muon", upstream), ("full_zo", local)):
                    print(f"{name:<14} {step:4d}", *(f"{v:19.4g}" for v in result))
            if not (local[0] < 1e-12 and local[1] == 0 and local[2] < 1e-6):
                raise AssertionError(f"LOZO direction mismatch at step {step}: {local}")


if __name__ == "__main__":
    main()
