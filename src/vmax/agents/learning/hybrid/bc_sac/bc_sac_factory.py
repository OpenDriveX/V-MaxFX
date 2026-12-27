# Copyright 2025 Valeo.


"""Factory functions for the BC-SAC algorithm."""

from typing import Any

import flax
import jax
import optax

from vmax.agents import datatypes, networks
from vmax.agents.learning._common import (
    compute_imitation_action_loss,
    make_action_distribution,
    make_il_sgd_step,
    make_sac_losses,
    make_sac_rl_sgd_step,
    make_stochastic_inference_fn,
)
from vmax.agents.pipeline import pmap


@flax.struct.dataclass
class BCSACNetworkParams:
    """Parameters for BC-SAC network."""

    policy: datatypes.Params
    value: datatypes.Params
    target_value: datatypes.Params


@flax.struct.dataclass
class BCSACNetworks:
    """BC-SAC network."""

    policy_network: Any
    value_network: Any
    parametric_action_distribution: Any
    rl_policy_optimizer: Any
    imitation_policy_optimizer: Any
    value_optimizer: Any


@flax.struct.dataclass
class BCSACTrainingState(datatypes.TrainingState):
    """Training state for BC-SAC algorithm."""

    params: BCSACNetworkParams
    rl_policy_optimizer_state: optax.OptState
    imitation_policy_optimizer_state: optax.OptState
    value_optimizer_state: optax.OptState
    il_gradient_steps: int = 0
    rl_gradient_steps: int = 0


def initialize(
    action_size: int,
    observation_size: int,
    env: Any,
    rl_learning_rate: float,
    imitation_learning_rate: float,
    network_config: dict,
    num_devices: int,
    key: jax.Array,
) -> tuple[BCSACNetworks, BCSACTrainingState, datatypes.Policy]:
    """Initialize the BC-SAC components for training.

    Args:
        action_size: Size of the action space.
        observation_size: Size of the observation space.
        env: Environment object providing necessary wrappers.
        rl_learning_rate: Learning rate for reinforcement learning.
        imitation_learning_rate: Learning rate for imitation learning.
        network_config: Dictionary with network configuration.
        num_devices: Number of devices for computation.
        key: Random key used for initialization.

    Returns:
        A tuple containing the networks, the replicated training state, and the policy function.

    """
    network = make_networks(
        observation_size=observation_size,
        action_size=action_size,
        unflatten_fn=env.get_wrapper_attr("features_extractor").unflatten_features,
        rl_learning_rate=rl_learning_rate,
        imitation_learning_rate=imitation_learning_rate,
        network_config=network_config,
    )

    policy_function = make_inference_fn(network)

    key_policy, key_value = jax.random.split(key)

    policy_params = network.policy_network.init(key_policy)
    rl_policy_optimizer_state = network.rl_policy_optimizer.init(policy_params)
    imitation_policy_optimizer_state = network.imitation_policy_optimizer.init(policy_params)
    value_params = network.value_network.init(key_value)
    value_optimizer_state = network.value_optimizer.init(value_params)

    init_params = BCSACNetworkParams(
        policy=policy_params,
        value=value_params,
        target_value=value_params,
    )

    training_state = BCSACTrainingState(
        params=init_params,
        rl_policy_optimizer_state=rl_policy_optimizer_state,
        imitation_policy_optimizer_state=imitation_policy_optimizer_state,
        value_optimizer_state=value_optimizer_state,
        env_steps=0,
        il_gradient_steps=0,
        rl_gradient_steps=0,
    )

    training_state = pmap.bcast_local_devices(training_state, num_devices)

    return network, training_state, policy_function


def make_inference_fn(sac_network: BCSACNetworks) -> datatypes.Policy:
    """Create the inference function for the BC-SAC network."""
    return make_stochastic_inference_fn(sac_network)


def make_networks(
    observation_size: int,
    action_size: int,
    unflatten_fn: callable,
    rl_learning_rate,
    imitation_learning_rate,
    network_config: dict,
) -> BCSACNetworks:
    """Create the networks required for BC-SAC training."""
    parametric_action_distribution = make_action_distribution(network_config, action_size)
    output_size = parametric_action_distribution.param_size

    policy_network = networks.make_policy_network(network_config, observation_size, output_size, unflatten_fn)
    value_network = networks.make_value_network(network_config, observation_size, action_size, unflatten_fn)

    rl_policy_optimizer = networks.flat_adam(rl_learning_rate)
    value_optimizer = networks.flat_adam(rl_learning_rate)
    imitation_policy_optimizer = networks.flat_adam(imitation_learning_rate)

    return BCSACNetworks(
        policy_network=policy_network,
        value_network=value_network,
        parametric_action_distribution=parametric_action_distribution,
        rl_policy_optimizer=rl_policy_optimizer,
        imitation_policy_optimizer=imitation_policy_optimizer,
        value_optimizer=value_optimizer,
    )


def make_rl_sgd_step(bc_sac_network: BCSACNetworks, alpha: float, discount: float, tau: float) -> callable:
    """Create the SGD step function for RL training."""
    value_loss, policy_loss = _make_rl_losses(bc_sac_network=bc_sac_network, alpha=alpha, discount=discount)
    return make_sac_rl_sgd_step(
        value_loss,
        policy_loss,
        bc_sac_network.rl_policy_optimizer,
        bc_sac_network.value_optimizer,
        tau,
        BCSACNetworkParams,
        "rl_policy_optimizer_state",
    )


def make_imitation_sgd_step(bc_sac_network: BCSACNetworks, loss_type: str) -> callable:
    """Create the SGD step function for imitation training."""
    policy_loss = _make_imitation_losses(bc_sac_network=bc_sac_network, loss_type=loss_type)
    return make_il_sgd_step(
        policy_loss,
        bc_sac_network.imitation_policy_optimizer,
        "imitation_policy_optimizer_state",
        loss_has_key=True,
    )


def _make_rl_losses(bc_sac_network: BCSACNetworks, alpha: float, discount: float) -> tuple[callable, callable]:
    """Generate the loss functions for RL training."""
    return make_sac_losses(
        bc_sac_network.policy_network,
        bc_sac_network.value_network,
        bc_sac_network.parametric_action_distribution,
        alpha,
        discount,
    )


def _make_imitation_losses(bc_sac_network: BCSACNetworks, loss_type: str) -> callable:
    """Generate the loss function for imitation training."""
    policy_network = bc_sac_network.policy_network
    dist = bc_sac_network.parametric_action_distribution

    def policy_loss(policy_params: datatypes.Params, transitions: datatypes.RLTransition, key: jax.Array) -> jax.Array:
        dist_params = policy_network.apply(policy_params, transitions.observation)
        action = dist.postprocess(dist.sample_no_postprocessing(dist_params, key))
        return compute_imitation_action_loss(action, transitions.action, loss_type)

    return policy_loss
