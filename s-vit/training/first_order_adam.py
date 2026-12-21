"""Fixed-iteration Q24 secret Adam for flattened first-order gradients."""
import math
from contextlib import nullcontext

from .secure import check_secret, negative_bit, precision, project_nonnegative


class SecretVectorAdam:
    def __init__(self, config, *, allow_numerical_failure=False, span=None, corrected_moments=False):
        self.config = config.validate()
        self.corrected_moments = corrected_moments
        self.allow_numerical_failure = allow_numerical_failure
        self.numerical_failures = []
        self.span = span or (lambda site: nullcontext())
        self.m = self.v = None
        self.step = 0

    def check(self, value, bound, site, lower=None):
        try:
            check_secret(value, bound, site, lower=lower)
        except ArithmeticError:
            if not self.allow_numerical_failure:
                raise
            self.numerical_failures.append({'step': self.step, 'site': site})

    def update(self, parameters, gradient, *, pool_squares=None, expand_inverse=None):
        # Optional pooled moments for the G2 row-Adam diagnostic only.
        if (pool_squares is None) != (expand_inverse is None) or (pool_squares and not self.corrected_moments):
            raise ValueError('pooled second moments require corrected moments and inverse expansion')
        p = self.config
        with self.span('gradient_check'):
            gradient = precision(gradient, 24)
            self.step += 1
            self.check(gradient, p.c_bound, 'adam.gradient')
        with self.span('moments'):
            if self.corrected_moments:
                squares = gradient.square() if pool_squares is None else pool_squares(gradient)
                # Maintain the bias-corrected averages directly. In Q24,
                # forming .001*g^2 before bias correction loses small gradients.
                if self.step == 1:
                    self.m, self.v = gradient, squares
                else:
                    a = (1-p.beta1)/(1-p.beta1**self.step)
                    b = (1-p.beta2)/(1-p.beta2**self.step)
                    self.m = self.m + a*(gradient-self.m)
                    self.v = self.v + b*(squares-self.v)
                mh, vh = self.m, self.v
            else:
                if self.m is None:
                    self.m, self.v = gradient * 0, gradient * 0
                self.m = p.beta1*self.m + (1-p.beta1)*gradient
                self.v = p.beta2*self.v + (1-p.beta2)*gradient.square()
                mh = self.m / (1-p.beta1**self.step)
                vh = self.v / (1-p.beta2**self.step)
        # The sign is Q0; multiplying by it keeps Q24 without a truncation,
        # avoiding a fresh negative rounding error on exact zero entries.
        with self.span('variance_check'):
            vh = project_nonnegative(vh)
            self.check(vh, p.c_bound**2 + .01, 'adam.v_hat', lower=0)
        with self.span('sqrt_init'):
            hi, lo = vh*0 + math.sqrt(p.c_bound**2+.01), vh*0
        for i in range(p.sqrt_iters):
            with self.span(f'sqrt_{i+1}_of_{p.sqrt_iters}'):
                middle = (lo+hi)*.5
                choose_low = precision(1-negative_bit(vh-middle*middle), 24)
                lo = choose_low*middle + (1-choose_low)*lo
                hi = choose_low*hi + (1-choose_low)*middle
        with self.span('reciprocal_init'):
            denominator = (lo+hi)*.5 + p.epsilon
            inverse = denominator*0 + 1/(math.sqrt(p.c_bound**2+.01)+p.epsilon)
        for i in range(p.reciprocal_iters):
            with self.span(f'reciprocal_{i+1}_of_{p.reciprocal_iters}'):
                inverse = inverse*(2-denominator*inverse)
        with self.span('reciprocal_check'):
            self.check(denominator*inverse-1, .02, 'adam.reciprocal_residual')
        with self.span('parameter_update'):
            if expand_inverse is not None:
                inverse = expand_inverse(inverse)
            bits = parameters._tensor.encoder.scale.bit_length() - 1
            return parameters - precision(p.lr*mh*inverse, bits)
