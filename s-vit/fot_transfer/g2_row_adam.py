"""One second moment per classifier weight row, plus a separate moment per bias."""
import torch


def owner_products(g):
    # Local to the logit recipient. g already includes the mean loss's 1/B.
    slopes = g.t()
    outer = slopes.unsqueeze(2) * slopes.unsqueeze(1)
    return torch.cat((outer.flatten(1), slopes.sum(1, keepdim=True).square()), dim=1)


def row_squares(gradient, cat=torch.cat):
    """Direct control, for both torch and CrypTen. Bias is the final column."""
    squares = gradient.square()
    d = gradient.size(1)-1
    return cat([squares[:, :d].sum(dim=1, keepdim=True)*(1./d), squares[:, d:]], dim=1)


def batch_gram(features):
    """For the current ordered batch only. No bias column. Keep secret in MPC."""
    d = features.size(1)
    if not 1 <= d <= 768:
        raise ValueError('expected 1..768 feature coordinates')
    # With |x|<=32, the pre-truncation Q48 dot product is <=768*2**48.
    scaled = features*(1./32)
    return scaled.matmul(scaled.t())*(1024./d)


def contract(gram, products, cat=torch.cat):
    """Secret contraction with the owner's shared outer products."""
    weights = products[:, :-1].matmul(gram.reshape(-1, 1))
    return cat([weights, products[:, -1:]], dim=1)


def expand_row(inverse, d, cat=torch.cat):
    return cat([inverse[:, :1].expand(inverse.size(0), d), inverse[:, 1:]], dim=1)


class PlainRowAdam:
    """Reference for row Adam. Pool squares directly, independent of the Gram path."""
    def __init__(self, config):
        self.config = config
        self.step = 0

    def update(self, h, grad):
        self.step += 1
        p = self.config
        squares = row_squares(grad)
        if self.step == 1:
            self.m, self.v = grad.clone(), squares
        else:
            self.m.lerp_(grad, (1-p.beta1)/(1-p.beta1**self.step))
            self.v.lerp_(squares, (1-p.beta2)/(1-p.beta2**self.step))
        inv = (self.v.sqrt()+p.epsilon).reciprocal()
        return h - p.lr*self.m*expand_row(inv, h.size(1)-1)
