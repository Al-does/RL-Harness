"""Controlled Wing for small Cartesian products of independent factors."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from envs.hmm import HMMModel, compose_hmm_factors
from envs.hmm.jax_env import EdgeTask, JaxControlledHMMEnv
from envs.wing.model import wing_model
from envs.wing.tasks.reward_state import WingRewardTask


def wing_task(
    model: HMMModel,
    *,
    reward_state: int = 0,
    rewarded_factors: tuple[int, ...] = (0,),
    alpha: float = 0.94,
    x: float = 0.4,
    strength: float = 0.15,
) -> EdgeTask:
    """Tabulate Wing's controlled kernels, action encodings and arrival rewards."""
    reference = WingRewardTask(
        model=model,
        reward_state=reward_state,
        rewarded_factors=rewarded_factors,
        alpha=alpha,
        x=x,
        strength=strength,
    )
    # Pay the Kronecker cost once at construction. The initial edge uses
    # model.edge_transition_matrices independently of this action table.
    num_actions = int(reference.action_space.n)
    actions = range(num_actions)
    kernels = np.stack(
        [
            reference.resolve_action(action, 0, model).edge_transition_matrices
            for action in actions
        ]
    )
    features = np.stack([reference.encode_action(action) for action in actions])
    states = np.unravel_index(np.arange(model.n_states), (3,) * reference.n_factors)
    hits = [states[index] == reward_state for index in reference.rewarded_factors]
    rewards = jnp.asarray(np.mean(hits, axis=0), jnp.float32)

    def reward(event, memory):
        return rewards[event.state_after], memory

    return EdgeTask(num_actions, kernels, reward, action_features=features)


def make_wing_env(
    *,
    n_factors: int = 2,
    reward_state: int = 0,
    rewarded_factors: tuple[int, ...] = (0,),
    alpha: float = 0.94,
    x: float = 0.4,
    strength: float = 0.15,
    episode_length: int = 1024,
    delay: int = 0,
    track_belief: bool = False,
) -> JaxControlledHMMEnv:
    """Build a dense Wing pilot. Each additional factor multiplies table size by 54."""
    if type(n_factors) is not int or not 1 <= n_factors <= 3:
        raise ValueError("the dense Wing pilot supports one to three factors")
    model = compose_hmm_factors([wing_model(alpha, x)] * n_factors)
    task = wing_task(
        model,
        reward_state=reward_state,
        rewarded_factors=rewarded_factors,
        alpha=alpha,
        x=x,
        strength=strength,
    )
    return JaxControlledHMMEnv(
        model,
        task,
        episode_length=episode_length,
        delay=delay,
        track_belief=track_belief,
    )
