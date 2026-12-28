"""Standard Google ViT-B/16 in the transfer runner's parameter layout."""
import torch
import torch.nn.functional as F

from training.model import PlainOps
from .vit21k_probe import CHECKPOINT_SHA256, load_vit


@torch.no_grad()
def unpack(model):
    enc = model.transformer.encoder
    emb = model.transformer.embeddings
    params = {'pos': emb.position_embeddings.detach(), 'cls': emb.cls_token.detach()}

    def layer(name, module):
        for attr in ('weight', 'bias'):
            params[name+'.'+attr] = getattr(module, attr).detach()

    layer('conv', emb.patch_embeddings)
    layer('norm', enc.encoder_norm)
    layer('head', model.head)
    blocks = []
    for i, block in enumerate(enc.layer):
        attn = block.attn
        prefix = f'b{i}.'
        for name, module in [('pre', block.attention_norm), ('norm', block.ffn_norm),
                             ('proj', attn.out), ('fc1', block.ffn.fc1), ('fc2', block.ffn.fc2)]:
            layer(prefix+name, module)
        for attr in ('weight', 'bias'):
            params[prefix+'qkv.'+attr] = torch.cat([getattr(m, attr)
                                                    for m in (attn.query, attn.key, attn.value)])
        blocks.append(dict(paths=['softmax']*attn.num_attention_heads,
                           pre_eps=block.attention_norm.eps, norm_eps=block.ffn_norm.eps))
    spec = dict(dim=model.head.in_features, classes=model.head.out_features,
                patches=emb.position_embeddings.shape[1]-1, stride=emb.patch_embeddings.stride,
                padding=emb.patch_embeddings.padding, blocks=blocks, pre_ln_ffn=True,
                norm_eps=enc.encoder_norm.eps)
    return spec, params


def load_original(path, smoke, *, classes):
    spec, params = unpack(load_vit(path, 'cpu', num_classes=classes))
    meta = dict(backbone='original_vit_b16_21k', checkpoint_sha256=CHECKPOINT_SHA256,
                resize='224 bilinear', mean=.5, std=.5, smoke=smoke, dropout=0.)
    return spec, params, meta


class OriginalOps(PlainOps):
    """Standard pre-LN ViT. No residual rescaling, G2 functions or MPC range checks."""
    def __init__(self, params, prompt_tokens=0):
        super().__init__(params)
        self.prompt_tokens = prompt_tokens

    def attention(self, q, k, v, block, spec):
        scores = (q @ k.transpose(-1, -2)) / (q.shape[-1]**.5)
        return scores.softmax(-1) @ v

    def gelu(self, x):
        return F.gelu(x)

    def norm(self, x, name, epsilon):
        return F.layer_norm(x, (x.shape[-1],), self.params[name+'.weight'],
                            self.params[name+'.bias'], epsilon)

    def check(self, x, bound, site):
        pass
