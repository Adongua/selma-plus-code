"""Distill a Google ViT-B/16 into the existing training.model forward layout."""
from collections import Counter

import torch
import torch.nn.functional as F

from training.model import PlainOps, forward_prefix
from sgelu.sgelu import g2
from sgelu.wide_range import WideGeLUProfile
from .reference import grouped_hattention, lsa_attention, mixer_attention, rsa_attention

EPS = round(1e-5 * 2**17) / 2**17
CALIBRATION_MIN = .002
FORMAT = 'vit21k_hattention_cifar10_v1'
IMAGENET_FORMAT = 'vit21k_hattention_imagenet1k_v1'
IMAGENET_G2_FORMAT = 'vit21k_hattention_imagenet1k_layer_g2_v1'
CIFAR_G2_FORMAT = 'vit21k_hattention_cifar10_layer_g2_v1'
CIFAR100_G2_FORMAT = 'vit21k_hattention_cifar100_layer_g2_v1'
TINY_IMAGENET_G2_FORMAT = 'vit21k_hattention_tiny_imagenet200_layer_g2_v1'
G2_FORMATS = {10: CIFAR_G2_FORMAT, 100: CIFAR100_G2_FORMAT, 200: TINY_IMAGENET_G2_FORMAT,
              1000: IMAGENET_G2_FORMAT}
PATHS = ('rsa', 'lsa', 'mixer')


def round_q17(value):
    """Snap public input or owner weights to the nearest representable Q17 value."""
    return torch.round(value * 131072) / 131072


def layout(paths, classes=10, *, gelu_mus=None):
    if classes not in G2_FORMATS or (classes in (100, 200) and gelu_mus is None):
        raise ValueError('unsupported number of classes')
    if len(paths) != 12 or any(len(row) != 12 or set(row) - set(PATHS) for row in paths):
        raise ValueError('expected 12 layers of 12 fixed hAttention heads')
    blocks = [dict(paths=list(row), pre_eps=1e-6, norm_eps=1e-6) for row in paths]
    source = FORMAT if classes == 10 else IMAGENET_FORMAT
    if gelu_mus is not None:
        if len(gelu_mus) != len(blocks):
            raise ValueError('expected one public G2 mu per block')
        source = G2_FORMATS[classes]
        for block, mu in zip(blocks, gelu_mus):
            if type(mu) is not float:
                raise ValueError('missing or invalid public G2 mu')
            block['gelu_mu'] = WideGeLUProfile(mu=mu).mu
    return dict(dim=768, patches=196, grid=[14, 14], image_shape=[3, 224, 224],
                stride=[16, 16], padding=[0, 0], blocks=blocks, norm_eps=1e-6,
                classes=classes, fixture=False, source=source,
                pre_ln_ffn=True)


def shapes(classes=10):
    required = {'cls': (1, 1, 768), 'pos': (1, 197, 768)}
    layers = {'conv': (768, 3, 16, 16), 'norm': (768,), 'head': (classes, 768)}
    for i in range(12):
        for tag, shape in [('pre', (768,)), ('norm', (768,)), ('qkv', (2304, 768)),
                           ('proj', (768, 768)), ('fc1', (3072, 768)), ('fc2', (768, 3072))]:
            layers[f'b{i}.{tag}'] = shape
    for key, shape in layers.items():
        required[key + '.weight'] = shape
        required[key + '.bias'] = (shape[0],)
    return required


def validate(spec, params):
    mus = None
    if spec.get('source') in G2_FORMATS.values():
        mus = [b.get('gelu_mu') for b in spec['blocks']]
    if spec != layout([b['paths'] for b in spec['blocks']], spec['classes'], gelu_mus=mus):
        raise ValueError('wrong ViT-B/16 layout')
    if {k: tuple(v.shape) for k, v in params.items()} != shapes(spec['classes']):
        raise ValueError('wrong ViT-B/16 parameter shapes')
    for name, p in params.items():
        bound = 4 if name.rpartition('.')[0].split('.')[-1] in ('norm', 'pre') else 64
        if not p.is_floating_point() or not (p.abs().amax() <= bound):
            raise ArithmeticError(f'out of range or nonfinite parameters: {name}')


def load_student(path, device='cpu', dtype=torch.float64):
    """Load a candidate. This does not certify any input or any MPC backend."""
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if obj['format'] not in (FORMAT, IMAGENET_FORMAT, *G2_FORMATS.values()) or obj['format'] != obj['spec']['source']:
        raise ValueError('not a ViT-B/16 hAttention student')
    spec, params = obj['spec'], obj['params']
    validate(spec, params)
    return spec, {k: v.to(device=device, dtype=dtype) for k, v in params.items()}


def fit_path(candidate, target):
    """Fit a single gain per head plus channel bias, giving CLS extra weight."""
    def mean(x):
        return 0.75 * x.mean((0, 2)) + 0.25 * x[:, :, 0].mean(0)

    x, y = mean(candidate), mean(target)
    xc, yc = candidate - x[:, None], target - y[:, None]
    gain = (mean(xc * yc).sum(-1) / mean(xc.square()).sum(-1).clamp_min(1e-8)).clamp(-3, 3)
    err = mean((gain[:, None, None] * xc - yc).square()).mean(-1)
    return err, gain, y - gain[:, None] * x


def choose_paths(errors, rsa_cap):
    """Minimize additive per-head error with at most rsa_cap RSA heads."""
    if not 0 <= rsa_cap <= len(errors):
        raise ValueError('invalid RSA cap')
    choices = [1 if lsa <= mixer else 2 for _, lsa, mixer in errors]
    saved = [row[j] - row[0] for row, j in zip(errors, choices)]
    for i in sorted(range(len(errors)), key=saved.__getitem__, reverse=True)[:rsa_cap]:
        if saved[i] > 0:
            choices[i] = 0
    return choices


def _shrink(peak, target):
    return (target / peak.clamp_min(1e-8)).clamp(max=1)


@torch.no_grad()
def calibrate(teacher, images, rsa_cap=6, chunk=8, *, layer_fits=None):
    """Select and fold public calibration constants. The teacher stays untouched."""
    params, routes, records = {}, [], []
    def copy_layer(name, layer):
        for attr in ('weight', 'bias'):
            params[name + '.' + attr] = getattr(layer, attr).detach().clone()

    emb = teacher.transformer.embeddings
    enc = teacher.transformer.encoder
    copy_layer('conv', emb.patch_embeddings)
    params['cls'] = emb.cls_token.detach().clone()
    params['pos'] = emb.position_embeddings.detach().clone()
    copy_layer('norm', enc.encoder_norm)
    copy_layer('head', teacher.head)
    tokens = emb(images)
    peak = tokens.abs().amax()
    for i, block in enumerate(enc.layer):
        key = f'b{i}.'
        att = block.attn
        for tag, layer in [('pre', block.attention_norm), ('norm', block.ffn_norm),
                           ('proj', att.out), ('fc1', block.ffn.fc1), ('fc2', block.ffn.fc2)]:
            copy_layer(key + tag, layer)
        for attr in ('weight', 'bias'):
            params[key + 'qkv.' + attr] = torch.cat(
                [getattr(layer, attr) for layer in (att.query, att.key, att.value)])
        u = block.attention_norm(tokens)
        q, k, v = [att.transpose_for_scores(layer(u)) for layer in (att.query, att.key, att.value)]
        peaks = [a.abs().amax((0, 2, 3)) for a in (q, k, v)]
        score_max = torch.stack([(a @ b.transpose(-1, -2)).abs().amax((0, 2, 3)) / 8
                                 for a, b in zip(q.split(chunk), k.split(chunk))]).amax(0)
        qk_scale = torch.minimum(_shrink(score_max, .75).sqrt(),
                                 _shrink(torch.maximum(peaks[0], peaks[1]), 7))
        v_scale = _shrink(peaks[2], 8)
        # Chunk N x N scores. Fit the output projection with unscaled V.
        target, rsa, minima = [], [], []
        for a, b, c in zip(q.split(chunk), k.split(chunk), v.split(chunk)):
            target.append(((a @ b.transpose(-1, -2)) / 8).softmax(-1) @ c)
            out, aux = rsa_attention(a * qk_scale[:, None, None], b * qk_scale[:, None, None],
                                     c, epsilon=EPS, return_aux=True)
            rsa.append(out)
            minima.append(aux['denominator'].amin((0, 2, 3)))
            del aux
        target = torch.cat(target)
        fits = [fit_path(torch.cat(rsa), target), fit_path(lsa_attention(q, k, v, 1/8), target),
                fit_path(mixer_attention(v, (14, 14)), target)]
        denominator_min = torch.stack(minima).amin(0)
        errors = torch.stack([fit[0] for fit in fits], 1)
        errors[denominator_min < CALIBRATION_MIN, 0] = torch.inf
        chosen = choose_paths(errors.tolist(), rsa_cap)
        paths = [PATHS[j] for j in chosen]
        routes.append(paths)
        # LSA is linear in both Q and K. Invert their scaling in the projection.
        qk_scale = torch.where(torch.tensor([p == 'rsa' for p in paths], device=q.device),
                               qk_scale, _shrink(torch.maximum(peaks[0], peaks[1]), 7))
        factor = torch.stack([qk_scale, qk_scale, v_scale]).flatten().repeat_interleave(64)
        params[key + 'qkv.weight'].mul_(factor[:, None])
        params[key + 'qkv.bias'].mul_(factor)
        def affine(indices):
            gain = torch.stack([fits[j][1][h] for h, j in enumerate(indices)])
            offset = torch.stack([fits[j][2][h] for h, j in enumerate(indices)])
            gain = gain / v_scale / torch.stack([qk_scale[h].square() if j == 1 else q.new_ones(())
                                                 for h, j in enumerate(indices)])
            return gain, offset

        if layer_fits is None:
            gain, offset = affine(chosen)
            proj = params[key + 'proj.weight']
            params[key + 'proj.bias'].add_(proj @ offset.flatten())
            proj.mul_(gain.repeat_interleave(64))
        else:
            # Retain both fitted endpoints for the shared LSA/Mixer gate.
            # Fold only the selected endpoint into the projection after search.
            layer_fits.append([affine([0 if j == 0 else mode for j in chosen]) for mode in (1, 2)])
        mid = tokens + att.out(target.transpose(1, 2).reshape_as(tokens))
        channels, next_tokens = [], []
        for batch in mid.split(chunk):
            hidden = block.ffn.fc1(block.ffn_norm(batch))
            channels.append(hidden.abs().amax((0, 1)))
            next_tokens.append(batch + block.ffn.fc2(F.gelu(hidden)))
        tokens = torch.cat(next_tokens)
        peak = torch.maximum(peak, torch.maximum(mid.abs().amax(), tokens.abs().amax()))
        # GeLU/g2 is not homogeneous. Distillation recovers the approximation.
        hidden_max = torch.stack(channels).amax(0)
        scale = _shrink(hidden_max, 5)
        # Regress GeLU on the actual scaled g2, per channel. Accumulate
        # moments in chunks instead of retaining every 3072-wide activation.
        stats = []
        for batch in mid.split(chunk):
            z = block.ffn.fc1(block.ffn_norm(batch))
            a, b = g2(z * scale) / scale, F.gelu(z)
            stats.append(torch.stack([v.sum((0, 1)) for v in (a, b, a.square(), a*b)]))
        ma, mb, aa, ab = torch.stack(stats).sum(0) / (mid.shape[0] * mid.shape[1])
        slope = ((ab - ma*mb) / (aa - ma.square()).clamp_min(1e-7)).clamp(-1, 2)
        params[key + 'fc2.bias'].add_(block.ffn.fc2.weight @ (mb - slope*ma))
        params[key + 'fc1.weight'].mul_(scale[:, None])
        params[key + 'fc1.bias'].mul_(scale)
        params[key + 'fc2.weight'].mul_(slope / scale)
        records.append(dict(layer=i, paths=paths, teacher_gelu_abs_max=hidden_max.max().item(),
                            selected_mse=[float(errors[h, j]) for h, j in enumerate(chosen)]))
    # Check the full teacher path independently of the student approximations.
    n = min(chunk, len(images))
    reference = teacher(images[:n])[0]
    converted = teacher.head(enc.encoder_norm(tokens[:n])[:, 0])
    torch.testing.assert_close(converted, reference, atol=.002, rtol=.001)
    # Same positive scale on every residual branch of the pre-LN transformer.
    # LN epsilon stays representable in the existing wide profile.
    residual = min(1., 28 / peak.item())
    for name, value in params.items():
        if is_residual(name):
            value.mul_(residual)
    spec = layout(routes, teacher.head.out_features)
    validate(spec, params)
    return spec, params, dict(layers=records, teacher_residual_abs_max=peak.item(),
                              residual_scale=residual, samples=len(images),
                              teacher_logit_max_error=(converted-reference).abs().max().item(),
                              heads=dict(Counter(p for row in routes for p in row)))


def is_residual(name):
    return name in ('cls', 'pos') or name.startswith('conv.') or '.proj.' in name or '.fc2.' in name


class StudentOps(PlainOps):
    """Same paths as PlainOps, with optional per-site range collection."""
    def __init__(self, params, audit=False, *, prompt_tokens=0):
        super().__init__(params)
        self.audit = audit
        self.prompt_tokens = prompt_tokens
        self.extrema = {}
        self.limits = {}
        self.penalties = []

    def range_penalty(self):
        # Penalize incipient GeLU violations on public training images.
        # Leave the forward itself unchanged, including all outliers.
        values, self.penalties = self.penalties, []
        return torch.stack(values).sum()

    def observe(self, name, value, lower, upper):
        low, high = torch.aminmax(value.detach())
        if name in self.extrema:
            a, b = self.extrema[name]
            low, high = torch.minimum(a, low), torch.maximum(b, high)
        self.extrema[name] = (low, high)
        self.limits[name] = (lower, upper)

    def check(self, x, bound, site):
        if self.audit:
            self.observe(site, x, -bound, bound)
        elif torch.is_grad_enabled() and site.endswith('.gelu_input'):
            self.penalties.append(F.relu(x.abs().amax() / bound - .8).square())
        if site.endswith('.q'):
            self.prefix = site[:-1]

    def attention(self, q, k, v, block, spec):
        ids = [i for i, p in enumerate(block['paths']) if p == 'rsa']
        if self.audit and ids:
            _, aux = rsa_attention(q[:, ids], k[:, ids], v[:, ids], epsilon=EPS, return_aux=True)
            self.check(aux['scores'], 16 - 2**-17, self.prefix + 'rsa.score')
            # Keep the calibration margin in the ImageNet audit. Q17 rounding
            # can dominate the output of rows near the protocol minimum.
            minimum = CALIBRATION_MIN if spec.get('source') in (IMAGENET_FORMAT, *G2_FORMATS.values()) else .0005
            self.observe(self.prefix + 'rsa.denominator', aux['denominator'], minimum, 2048)
        return grouped_hattention(q, k, v, block['paths'], rho=q.shape[-1]**-.5,
                                  epsilon=EPS, patch_grid=tuple(spec['grid']),
                                  prompt_tokens=self.prompt_tokens)

    def report(self):
        if not self.audit or not self.extrema:
            raise RuntimeError('no audit data')
        sites, failures = {}, []
        for name, (lo, hi) in self.extrema.items():
            lower, upper = self.limits[name]
            if not torch.isfinite(lo) or not torch.isfinite(hi):
                raise ArithmeticError(f'nonfinite activation at {name}')
            sites[name] = [float(lo), float(hi)]
            if lo < lower or hi > upper:
                failures.append(name)
        return dict(sites=sites, failures=failures)


def classify(spec, ops, images):
    prompt = images.new_zeros((spec['patches'], spec['dim']))
    tokens = forward_prefix(spec, ops, images, prompt, len(spec['blocks']))
    ops.check(tokens, 64, 'final_norm_input')
    cls = ops.norm(tokens, 'norm', spec['norm_eps'])[:, 0]
    logits = ops.linear(cls, 'head')
    ops.check(logits, 64, 'logits')
    return logits, cls
