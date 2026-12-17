"""Fixed calibrated RSA positions and differentiable layer-level LSA/Mixer gates."""
import math

import torch
from torch import nn

from .config import HAttentionConfig
from .group_costs import load_complete_tables
from .reference import lsa_attention, mixer_attention, rsa_attention
from .rsa_wide_range import WideRSAProfile
from .search import discretize, SearchableHAttention
from .vit21k import CALIBRATION_MIN, EPS, StudentOps, layout


def costs(table_file, seconds, lsa_budget):
    if table_file:
        if not seconds or not 0 < seconds < math.inf:
            raise ValueError('provide an online attention budget in seconds with the measured table')
        tables, meta = load_complete_tables(table_file)
        expected = dict(shape_b_h_n_d=[1, 12, 197, 64], patch_grid=[14, 14], has_cls_token=True,
                        rho=1/8, world_size=3, ring3_precision_bits=17, input_precision_bits=17,
                        rsa_profile=vars(WideRSAProfile()))
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError('expected wide Q17 one-image ViT-B/16 group costs')
        return 'online_seconds', tables['online_seconds'], seconds
    if seconds is not None or not 1 <= lsa_budget <= 144:
        raise ValueError('seconds require measurements; LSA head budget must be in [1,144]')
    counts = torch.arange(13)
    table = (12 - counts[:, None] - counts[None, :]).clamp_min(0).double()
    return 'lsa_heads', table, lsa_budget


class Gate(nn.Module):
    """Same direct alpha and export interface as fixed_rsa_layer_lsa_mixer."""
    probabilities = SearchableHAttention.probabilities
    fixed_rsa_positions = True
    layer_alpha_mode = True
    denominator_min = CALIBRATION_MIN

    def __init__(self, paths, fits, table):
        super().__init__()
        self.config = HAttentionConfig(len(paths), tuple(paths), patch_grid=(14, 14))
        self.rsa = [i for i, p in enumerate(paths) if p == 'rsa']
        self.other = [i for i, p in enumerate(paths) if p != 'rsa']
        self.lsa_alpha = nn.Parameter(torch.tensor(.75))
        mask = torch.tensor([[p == 'rsa', p != 'rsa', p != 'rsa'] for p in paths])
        self.register_buffer('allowed_paths', mask)
        self.register_buffer('structure_logits', torch.zeros(len(paths), 3))
        self.register_buffer('observed_min_denominator', torch.full((len(paths),), torch.inf))
        self.register_buffer('gain', torch.stack([f[0] for f in fits]))
        self.register_buffer('offset', torch.stack([f[1] for f in fits]))
        self.lsa_cost = float(table[len(self.rsa), 0])
        self.mixer_cost = float(table[len(self.rsa), len(self.other)])

    def forward(self, q, k, v):
        result = torch.empty_like(v)
        if self.rsa:
            idx = self.rsa
            out, aux = rsa_attention(q[:, idx], k[:, idx], v[:, idx], epsilon=EPS, return_aux=True)
            with torch.no_grad():
                mins = aux['denominator'].amin((0, 2, 3))
                self.observed_min_denominator[idx] = torch.minimum(self.observed_min_denominator[idx], mins)
            result[:, idx] = (out * self.gain[0, idx, None, None] + self.offset[0, idx, None, :])
        if self.other:
            idx = self.other
            lsa = lsa_attention(q[:, idx], k[:, idx], v[:, idx], q.shape[-1]**-.5)
            mixer = mixer_attention(v[:, idx], (14, 14))
            lsa = lsa * self.gain[0, idx, None, None] + self.offset[0, idx, None, :]
            mixer = mixer * self.gain[1, idx, None, None] + self.offset[1, idx, None, :]
            result[:, idx] = self.lsa_alpha*lsa + (1-self.lsa_alpha)*mixer
        return result


class SearchOps(StudentOps):
    def __init__(self, params, spec, fits, budget):
        super().__init__(params)
        self.metric, self.table, self.limit = budget
        self.gates = nn.ModuleList([Gate(b['paths'], fit, self.table)
                                    for b, fit in zip(spec['blocks'], fits)]).to(params['cls'].device)
        if len(self.gates) != len(spec['blocks']):
            raise ValueError('missing layer fits')

    def attention(self, q, k, v, block, spec):
        return self.gates[int(self.prefix[1:-1])](q, k, v)

    def regularizer(self, lasso):
        cost = sum(g.lsa_alpha*g.lsa_cost + (1-g.lsa_alpha)*g.mixer_cost for g in self.gates)
        sparsity = sum(g.lsa_alpha.abs() for g in self.gates if g.other)
        return (cost/self.limit-1).clamp_min(0).square() + lasso*sparsity

    @torch.no_grad()
    def export(self):
        selected = discretize(self.gates, {self.metric: [self.table]*len(self.gates)},
                              {self.metric: self.limit})
        selected['discretization'] = 'fixed RSA, layer gates, Pareto DP over ' + self.metric
        selected['alpha'] = [float(g.lsa_alpha) for g in self.gates]
        selected['rsa_minima'] = [g.observed_min_denominator[g.rsa].tolist() for g in self.gates]
        for i, (gate, paths) in enumerate(zip(self.gates, selected['head_types'])):
            # The affine maps are before projection. Fold the offset before changing W.
            j = int('mixer' in paths)
            w = self.params[f'b{i}.proj.weight']
            self.params[f'b{i}.proj.bias'].add_(w @ gate.offset[j].flatten())
            w.mul_(gate.gain[j].repeat_interleave(gate.offset.shape[-1]))
        return layout(selected['head_types'], 1000), selected
