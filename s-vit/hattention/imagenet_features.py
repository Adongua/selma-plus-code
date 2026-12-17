"""Feature-only supervision. Only the teacher and student backbones are evaluated."""
import torch
import torch.nn.functional as F

from training.model import forward_blocks, forward_prefix

TAPS = (4, 8, 12)


@torch.no_grad()
def teacher_features(transformer, images):
    if transformer.training or len(transformer.encoder.layer) != TAPS[-1]:
        raise ValueError('expected a frozen ViT-B/16 in evaluation mode')
    hidden = transformer.embeddings(images)
    taps = []
    for i, block in enumerate(transformer.encoder.layer, 1):
        hidden, _ = block(hidden)
        if i in TAPS:
            taps.append(hidden)
    return taps, transformer.encoder.encoder_norm(hidden)[:, 0]


def token_loss(student, teacher):
    # Calibration rescales the residual stream. Compare tokens in normalized
    # coordinates and give CLS as much weight as the whole patch grid.
    def normalize(x):
        return F.layer_norm(x, (x.shape[-1],), eps=1e-6)

    error = (normalize(student) - normalize(teacher)).square()
    return (error[:, 0].mean() + error[:, 1:].mean()) / 2


def feature_objective(transformer, spec, ops, images):
    targets, cls_target = teacher_features(transformer, images)
    prompt = images.new_zeros((spec['patches'], spec['dim']))
    tokens = forward_prefix(spec, ops, images, prompt, TAPS[0])
    losses = [token_loss(tokens, targets[0])]
    for start, stop, target in zip(TAPS, TAPS[1:], targets[1:]):
        tokens = forward_blocks(spec, ops, tokens, start, stop)
        losses.append(token_loss(tokens, target))
    ops.check(tokens, 64, 'final_norm_input')
    cls = ops.norm(tokens, 'norm', spec['norm_eps'])[:, 0]
    cls_mse = F.mse_loss(cls, cls_target)
    return cls_mse + torch.stack(losses).mean(), (*losses, cls_mse)
