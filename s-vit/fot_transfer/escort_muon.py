"""One ZO-Muon update for a public-batch cost benchmark. No gradient reconstruction."""
import math

import numpy as np
import torch

from training.secure import SecretOps, precision
from .g2_cifar100_muon import gains
from .g2_mpc import OWNER, SEED

RANK = 64
SIGMA = .001
MATRIX_LR = .01
VECTOR_LR = .0001


class TransferOps(SecretOps):
    """G2 Q/V LoRA, with alpha = rank = 4, applied to the secret input."""
    def linear(self, x, name):
        y = super().linear(x, name)
        block = name.removesuffix('.qkv')
        if not name.endswith('.qkv') or block+'.q.A' not in self.params:
            return y
        d = x.shape[-1]

        def residual(part):
            key = block+'.'+part
            return x.matmul(self.params[key+'.A'].t()).matmul(self.params[key+'.B'].t())

        return self.cat([y[..., :d]+residual('q'), y[..., d:2*d], y[..., 2*d:]+residual('v')], -1)


def orthogonalize(x):
    """Five Newton-Schulz iterations on a Frobenius-normalized shared matrix."""
    flip = x.shape[0] > x.shape[1]
    if flip:
        x = x.t()
    for _ in range(5):
        gram = x.matmul(x.t())
        b = gram * -4.775 + gram.matmul(gram) * 2.0315
        x = x * 3.4445 + b.matmul(x)
    return x.t() if flip else x


class Directions:
    """Only public randomness. Never reseed the MPC random generators."""
    def __init__(self, trainable, q, scale, device):
        self.q, self.device = q, device
        self.shapes = {k: tuple(v.shape) for k, v in trainable.items()}
        self.gain = gains(trainable, scale)
        if 'prompt' in trainable:
            self.gain['prompt'] = scale
        self.basis, self.noise = {}, {k: [] for k in trainable}
        # Reproduce the first-step CPU streams of the plaintext optimizer.
        generator = torch.Generator().manual_seed(1_000_000_000 + SEED + 1)
        self.seed = int(np.random.RandomState([SEED, 1]).randint(1_000_000_000))
        for k, shape in self.shapes.items():
            if len(shape) >= 2:
                m = shape[0]
                a = torch.randn(m, min(RANK, m), generator=generator)
                p, r = torch.linalg.qr(a, mode='reduced')
                signs = torch.diagonal(r).sign()
                signs[signs == 0] = 1.
                self.basis[k] = (p * signs).to(device)

    def probe(self, weights, index):
        # Build each probe independently from the same unmodified shares.
        gen = torch.Generator().manual_seed(self.seed + index)
        params = dict(weights)
        for k, shape in self.shapes.items():
            p = self.basis.get(k)
            size = shape if p is None else (p.shape[1], math.prod(shape[1:]))
            u = torch.randn(size, generator=gen).to(self.device)
            self.noise[k].append(u)
            direction = u if p is None else p.matmul(u).reshape(shape)
            bits = 24 if k.startswith('head.') else 17
            delta = direction * (SIGMA*self.gain[k])
            params[k] = weights[k] + (delta * 2**bits).round() / 2**bits
        return params

    def update(self, weights, losses, rank, share):
        """P1 knows all losses and public directions. It can normalize the q
        coefficients for each matrix locally. Only shares enter the MPC polynomial.
        """
        if rank == OWNER:
            if len(losses) != self.q+1:
                raise ValueError('Missing ZO-Muon loss')
            slopes = (torch.stack(losses[1:])-losses[0]) / (self.q * SIGMA)
        for k, shape in self.shapes.items():
            noise = torch.stack(self.noise.pop(k)).reshape(self.q, -1)
            coeff = None
            if rank == OWNER:
                coeff = slopes
                if k in self.basis:
                    norm = slopes.matmul(noise.double()).norm()
                    coeff = slopes / (norm + 1e-7)
            secret = share(coeff, (self.q,), 24, OWNER)
            low = secret.reshape(1, self.q).matmul(noise)
            if k in self.basis:
                p = self.basis[k]
                x = orthogonalize(low.reshape(p.shape[1], -1))
                change = x.t().matmul(p.t()).t() * (self.gain[k]*MATRIX_LR)
            else:
                change = low * (self.gain[k]*VECTOR_LR)
            bits = 24 if k.startswith('head.') else 17
            weights[k] = weights[k] - precision(change.reshape(shape), bits)
