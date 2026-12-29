# Copyright 2024 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Code source: https://github.com/google/brax/blob/main/brax/training/distribution.py

"""Probability distributions in JAX."""

import abc

import jax
import jax.numpy as jnp


class ParametricDistribution(abc.ABC):
    """Abstract class for parametric (action) distribution."""

    def __init__(self, param_size, postprocessor, event_ndims, reparametrizable):
        """Abstract class for parametric (action) distribution.

        Specifies how to transform distribution parameters (i.e. policy output)
        into a distribution over actions.

        Args:
          param_size: size of the parameters for the distribution
          postprocessor: bijector which is applied after sampling (in practice, it's
            tanh or identity)
          event_ndims: rank of the distribution sample (i.e. action)
          reparametrizable: is the distribution reparametrizable

        """
        self._param_size = param_size
        self._postprocessor = postprocessor
        self._event_ndims = event_ndims  # rank of events
        self._reparametrizable = reparametrizable
        assert event_ndims in [0, 1]

    @abc.abstractmethod
    def create_dist(self, parameters):
        """Creates distribution from parameters."""

    @property
    def param_size(self):
        return self._param_size

    @property
    def reparametrizable(self):
        return self._reparametrizable

    def postprocess(self, event):
        return self._postprocessor.forward(event)

    def inverse_postprocess(self, event):
        return self._postprocessor.inverse(event)

    def sample_no_postprocessing(self, parameters, seed):
        return self.create_dist(parameters).sample(seed=seed)

    def sample(self, parameters, seed):
        """Returns a sample from the postprocessed distribution."""
        return self.postprocess(self.sample_no_postprocessing(parameters, seed))

    def mode(self, parameters):
        """Returns the mode of the postprocessed distribution."""
        return self.postprocess(self.create_dist(parameters).mode())

    def log_prob(self, parameters, actions):
        """Compute the log probability of actions."""
        dist = self.create_dist(parameters)
        log_probs = dist.log_prob(actions)
        log_probs -= self._postprocessor.forward_log_det_jacobian(actions)

        if self._event_ndims == 1:
            log_probs = jnp.sum(log_probs, axis=-1)  # sum over action dimension

        return log_probs

    def entropy(self, parameters, seed):
        """Return the entropy of the given distribution."""
        dist = self.create_dist(parameters)
        entropy = dist.entropy()
        entropy += self._postprocessor.forward_log_det_jacobian(dist.sample(seed=seed))

        if self._event_ndims == 1:
            entropy = jnp.sum(entropy, axis=-1)

        return entropy


class NormalDistribution:
    """Normal distribution."""

    def __init__(self, loc, scale):
        self.loc = loc
        self.scale = scale

    def sample(self, seed):
        return jax.random.normal(seed, shape=self.loc.shape) * self.scale + self.loc

    def mode(self):
        return self.loc

    def log_prob(self, x):
        log_unnormalized = -0.5 * jnp.square((x - self.loc) / self.scale)
        log_normalization = 0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(self.scale)

        return log_unnormalized - log_normalization

    def entropy(self):
        log_normalization = 0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(self.scale)
        entropy = 0.5 + log_normalization

        return entropy * jnp.ones_like(self.loc)


class TanhBijector:
    """Tanh Bijector."""

    def forward(self, x):
        return jnp.tanh(x)

    def inverse(self, y):
        return jnp.arctanh(y)

    def forward_log_det_jacobian(self, x):
        # log(1 - tanh^2(x)) is even in x; using |x| avoids (+inf - inf) = NaN at x = -inf.
        ax = jnp.abs(x)
        return 2.0 * (jnp.log(2.0) - ax - jax.nn.softplus(-2.0 * ax))


class NormalTanhDistribution(ParametricDistribution):
    """Normal distribution followed by tanh."""

    def __init__(self, event_size, min_std=0.001):
        """Initialize the distribution.

        Args:
          event_size: the size of events (i.e. actions).
          min_std: minimum std for the gaussian.

        """
        # We apply tanh to gaussian actions to bound them.
        # Normally we would use TransformedDistribution to automatically
        # apply tanh to the distribution.
        # We can't do it here because of tanh saturation
        # which would make log_prob computations impossible. Instead, most
        # of the code operate on pre-tanh actions and we take the postprocessor
        # jacobian into account in log_prob computations.
        super().__init__(param_size=2 * event_size, postprocessor=TanhBijector(), event_ndims=1, reparametrizable=True)
        self._min_std = min_std

    def create_dist(self, parameters):
        loc, scale = jnp.split(parameters, 2, axis=-1)
        scale = jax.nn.softplus(scale) + self._min_std

        return NormalDistribution(loc=loc, scale=scale)


class AffineBijector:
    """Affine bijector that maps the support of the beta from [0,1] to [-1,1]."""

    def forward(self, x):
        return 2.0 * x - 1.0

    def inverse(self, y):
        return 0.5 * (y + 1.0)

    def forward_log_det_jacobian(self, x):
        return jnp.full_like(x, jnp.log(2.0))


class Beta:
    def __init__(self, alpha, beta, key=None):
        self.alpha = alpha
        self.beta = beta
        self._key = jax.random.PRNGKey(0) if key is None else key
        self.epsilon = 1e-6

    def sample(self, seed):
        sample = jax.random.beta(seed, self.alpha, self.beta, shape=self.alpha.shape)

        return jnp.clip(sample, self.epsilon, 1.0 - self.epsilon)

    def mode(self, key=None):
        # default value should not be used
        default = 0.5
        # returning a value of 1 or 0 will cause the log_prob to return -inf
        epsilon = 1e-6

        # case if alpha, beta > 1 (double-where keeps backward gradients finite at alpha=beta=1)
        mask_uni = (self.alpha > 1.0) & (self.beta > 1.0)
        safe_denom = jnp.where(mask_uni, self.alpha + self.beta - 2.0, 1.0)
        mode = jnp.where(mask_uni, (self.alpha - 1.0) / safe_denom, 0.5)

        # case if alpha = beta = 1 (uniform distribution)
        mask = (self.alpha == 1.0) & (self.beta == 1.0)
        mode = jnp.where(mask, default, mode)

        # case if alpha >= 1, beta <= 1, alpha != beta
        mask = (self.alpha >= 1.0) & (self.beta <= 1.0) & (self.alpha != self.beta)
        mode = jnp.where(mask, 1.0 - epsilon, mode)

        # case if alpha <= 1, beta >= 1, alpha != beta
        mask = (self.alpha <= 1.0) & (self.beta >= 1.0) & (self.alpha != self.beta)
        mode = jnp.where(mask, epsilon, mode)

        # case if alpha, beta < 1 (u shape distribution with 2 modes 0 and 1)
        mask = (self.alpha < 1.0) & (self.beta < 1.0)
        rng_key = self._key if key is None else key
        bernouilli = jax.random.bernoulli(rng_key, 0.5, shape=self.alpha.shape)
        bernouilli = jnp.where(bernouilli == 1, 1.0 - epsilon, epsilon)
        mode = jnp.where(mask, bernouilli, mode)

        return mode

    def log_prob(self, x):
        x = jnp.asarray(x, dtype=jnp.float32)
        out_of_bounds = (x < 0.0) | (x > 1.0)
        zero_x_case = (self.alpha == 1.0) & (x == 0.0)
        one_x_case = (self.beta == 1.0) & (x == 1.0)
        # Double-where prevents NaN reverse-mode gradients through log(0) in unselected branches.
        safe_x_log = jnp.where(zero_x_case | out_of_bounds, 1.0, x)
        safe_x_log1p = jnp.where(one_x_case | out_of_bounds, 0.0, x)
        log_x = jnp.where(zero_x_case, 0.0, (self.alpha - 1.0) * jnp.log(safe_x_log))
        log_1mx = jnp.where(one_x_case, 0.0, (self.beta - 1.0) * jnp.log1p(-safe_x_log1p))
        lp = log_x + log_1mx - jax.scipy.special.betaln(self.alpha, self.beta)
        return jnp.where(out_of_bounds, jnp.nan, lp)

    def entropy(self):
        a = self.alpha
        b = self.beta
        return (
            jax.scipy.special.betaln(a, b)
            - (a - 1.0) * jax.scipy.special.digamma(a)
            - (b - 1.0) * jax.scipy.special.digamma(b)
            + (a + b - 2.0) * jax.scipy.special.digamma(a + b)
        )


class BetaDistribution(ParametricDistribution):
    def __init__(self, event_size):
        """Initialize the distribution.

        Args:
          event_size: the size of events (i.e. actions).
          min_std: minimum std for the gaussian.

        """
        super().__init__(
            param_size=2 * event_size,
            postprocessor=AffineBijector(),
            event_ndims=1,
            reparametrizable=True,
        )

    def create_dist(self, parameters, is_unimodal=True):
        alpha, beta = jnp.split(parameters, 2, axis=-1)
        # Ensure unimodal distrbution with alpha, beta > 1
        alpha = jax.nn.softplus(alpha) + is_unimodal
        beta = jax.nn.softplus(beta) + is_unimodal

        return Beta(alpha, beta)
