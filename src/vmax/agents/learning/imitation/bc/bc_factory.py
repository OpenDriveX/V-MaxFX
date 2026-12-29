# Copyright 2025 Valeo.

"""Factory functions for the Behavioral Cloning (BC) algorithm."""

from typing import Any

import flax
import jax
import optax

from vmax.agents import datatypes, networks
from vmax.agents.learning._common import compute_imitation_action_loss, make_il_sgd_step
from vmax.agents.pipeline import pmap


@flax.struct.dataclass
class BCNetworkParams:
    """Parameters for BC network."""

    policy: datatypes.Params


@flax.struct.dataclass
class BCNetwork:
    """BC network."""

    policy_network: Any
    optimizer: Any


@flax.struct.dataclass
class BCTrainingState(datatypes.TrainingState):
    """Training state for BC algorithm."""

    params: BCNetworkParams
    optimizer_state: optax.OptState
    il_gradient_steps: int


def initialize(
    action_size: int,
    observation_size: int,
    env: Any,
    learning_rate: float,
    network_config: dict,
    num_devices: int,
    key: jax.Array,
) -> tuple[BCNetwork, BCTrainingState, datatypes.Policy]:
    """Initialize BC components.

    Args:
        action_size: Size of the action space.
        observation_size: Size of the observation space.
        env: Environment instance with a features extractor.
        learning_rate: Learning rate for the optimizer.
        network_config: Network configuration dictionary.
        num_devices: Number of devices to use.
        key: Random key for initialization.

    Returns:
        A tuple of (network, training_state, policy_function).

    """
    network = make_networks(
        observation_size=observation_size,
        action_size=action_size,
        unflatten_fn=env.get_wrapper_attr("features_extractor").unflatten_features,
        learning_rate=learning_rate,
        network_config=network_config,
    )

    policy_function = make_inference_fn(network)

    policy_params = network.policy_network.init(key)
    init_params = BCNetworkParams(policy=policy_params)
    optimizer_state = network.optimizer.init(init_params.policy)

    training_state = BCTrainingState(
        params=init_params,
        optimizer_state=optimizer_state,
        env_steps=0,
        il_gradient_steps=0,
    )

    training_state = pmap.bcast_local_devices(training_state, num_devices)

    return network, training_state, policy_function


def make_inference_fn(bc_network: BCNetwork) -> datatypes.Policy:
    """Create the inference function for the BC network.

    Args:
        bc_network: Instance of BCNetwork.

    Returns:
        A callable policy function.

    """

    def make_policy(params: datatypes.Params, deterministic: bool = False) -> datatypes.Policy:
        policy_network = bc_network.policy_network

        def policy(observations: jax.Array, key_sample: jax.Array = None) -> jax.Array:
            logits = policy_network.apply(params, observations)

            return logits, {}

        policy._deterministic = True
        return policy

    return make_policy


def make_networks(
    observation_size: int,
    action_size: int,
    unflatten_fn: callable,
    learning_rate: int,
    network_config: dict,
) -> BCNetwork:
    """Construct the BC network.

    Args:
        observation_size: Size of the observation space.
        action_size: Size of the action space.
        unflatten_fn: Function to unflatten network inputs.
        learning_rate: Learning rate used for the optimizer.
        network_config: Network configuration dictionary.

    Returns:
        An instance of BCNetwork.

    """
    policy_network = networks.make_policy_network(network_config, observation_size, action_size, unflatten_fn)
    optimizer = networks.flat_adam(learning_rate=learning_rate)

    return BCNetwork(policy_network=policy_network, optimizer=optimizer)


def make_sgd_step(bc_network: BCNetwork, loss_type: str) -> datatypes.LearningFunction:
    """Create the SGD step function for BC training."""
    policy_loss = _make_loss_fn(bc_network, loss_type)
    return make_il_sgd_step(policy_loss, bc_network.optimizer, "optimizer_state", loss_has_key=False)


def _make_loss_fn(bc_network: BCNetwork, loss_type: str):
    """Generate the loss function for BC training."""
    policy_network = bc_network.policy_network

    def compute_policy_loss(policy_params: datatypes.Params, transitions: datatypes.RLTransition) -> jax.Array:
        action = policy_network.apply(policy_params, transitions.observation)
        return compute_imitation_action_loss(action, transitions.action, loss_type)

    return compute_policy_loss
