# Copyright 2025 Valeo.

"""Factory functions for the Soft Actor-Critic (SAC) algorithm."""

from typing import Any

import flax
import jax
import optax

from vmax.agents import datatypes, networks
from vmax.agents.learning._common import (
    make_action_distribution,
    make_sac_losses,
    make_sac_rl_sgd_step,
    make_stochastic_inference_fn,
)
from vmax.agents.pipeline import pmap


@flax.struct.dataclass
class SACNetworkParams:
    """Parameters for SAC network."""

    policy: datatypes.Params
    value: datatypes.Params
    target_value: datatypes.Params


@flax.struct.dataclass
class SACNetworks:
    """SAC networks."""

    policy_network: Any
    value_network: Any
    parametric_action_distribution: Any
    policy_optimizer: Any
    value_optimizer: Any


@flax.struct.dataclass
class SACTrainingState(datatypes.TrainingState):
    """Training state for SAC algorithm."""

    params: SACNetworkParams
    policy_optimizer_state: optax.OptState
    value_optimizer_state: optax.OptState
    rl_gradient_steps: int


def initialize(
    action_size: int,
    observation_size: int,
    env: Any,
    learning_rate: float,
    network_config: dict,
    num_devices: int,
    key: jax.Array,
) -> tuple[SACNetworks, SACTrainingState, datatypes.Policy]:
    """Initialize SAC components.

    Args:
        action_size: Size of the action space.
        observation_size: Size of the observation space.
        env: Environment instance with a features extractor.
        learning_rate: Learning rate for the optimizers.
        network_config: Network configuration dictionary.
        num_devices: Number of devices to use.
        key: Random key for initialization.

    Returns:
        A tuple of (networks, training state, policy function).

    """
    network = make_networks(
        observation_size=observation_size,
        action_size=action_size,
        unflatten_fn=env.get_wrapper_attr("features_extractor").unflatten_features,
        learning_rate=learning_rate,
        network_config=network_config,
    )

    policy_function = make_inference_fn(network)

    key_policy, key_value = jax.random.split(key)

    policy_params = network.policy_network.init(key_policy)
    policy_optimizer_state = network.policy_optimizer.init(policy_params)
    value_params = network.value_network.init(key_value)
    value_optimizer_state = network.value_optimizer.init(value_params)

    init_params = SACNetworkParams(
        policy=policy_params,
        value=value_params,
        target_value=value_params,
    )

    training_state = SACTrainingState(
        params=init_params,
        policy_optimizer_state=policy_optimizer_state,
        value_optimizer_state=value_optimizer_state,
        env_steps=0,
        rl_gradient_steps=0,
    )

    training_state = pmap.bcast_local_devices(training_state, num_devices)

    return network, training_state, policy_function


def make_inference_fn(sac_network: SACNetworks) -> datatypes.Policy:
    """Create the policy inference function for SAC."""
    return make_stochastic_inference_fn(sac_network)


def make_networks(
    observation_size: int,
    action_size: int,
    unflatten_fn: callable,
    learning_rate: int,
    network_config: dict,
) -> SACNetworks:
    """Construct SAC networks."""
    parametric_action_distribution = make_action_distribution(network_config, action_size)
    output_size = parametric_action_distribution.param_size

    policy_network = networks.make_policy_network(network_config, observation_size, output_size, unflatten_fn)
    value_network = networks.make_value_network(network_config, observation_size, action_size, unflatten_fn)

    policy_optimizer = networks.flat_adam(learning_rate)
    value_optimizer = networks.flat_adam(learning_rate)

    return SACNetworks(
        policy_network=policy_network,
        value_network=value_network,
        parametric_action_distribution=parametric_action_distribution,
        policy_optimizer=policy_optimizer,
        value_optimizer=value_optimizer,
    )


def make_sgd_step(sac_network: SACNetworks, alpha: float, discount: float, tau: float) -> datatypes.LearningFunction:
    """Create the SGD step function for SAC."""
    value_loss, policy_loss = _make_loss_fn(sac_network=sac_network, alpha=alpha, discount=discount)
    return make_sac_rl_sgd_step(
        value_loss,
        policy_loss,
        sac_network.policy_optimizer,
        sac_network.value_optimizer,
        tau,
        SACNetworkParams,
        "policy_optimizer_state",
    )


def _make_loss_fn(sac_network: SACNetworks, alpha: float, discount: float) -> tuple[callable, callable]:
    """Define the loss functions for SAC."""
    return make_sac_losses(
        sac_network.policy_network,
        sac_network.value_network,
        sac_network.parametric_action_distribution,
        alpha,
        discount,
    )
