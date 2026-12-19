"""Scripted and distributional checks of compiled controlled Wing."""

from dataclasses import replace

import numpy as np
import pytest

from envs.hmm import TransitionEvent, compose_hmm_factors, condition_edge
from envs.wing import wing_model
from envs.wing.tasks.reward_state import WingRewardTask

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from envs.hmm.jax_env import JaxControlledHMMEnv  # noqa: E402
from envs.wing.jax_env import make_wing_env, wing_task  # noqa: E402


@pytest.mark.parametrize("strength,factors", [(0.15, (0,)), (1.0, (0, 1))])
def test_scripted_actions_match_numpy_kernels_features_posteriors_and_rewards(
    strength, factors
):
    kwargs = dict(strength=strength, reward_state=2, rewarded_factors=factors)
    model = compose_hmm_factors([wing_model(), wing_model()])
    reference = WingRewardTask(model=model, **kwargs)
    env = make_wing_env(**kwargs, episode_length=9, track_belief=True)
    assert env.obs_dim == 10 and env.num_actions == 9
    obs, state = jax.jit(env.reset)(jax.random.key(9))
    expected = condition_edge(
        model.initial_distribution, model.edge_transition_matrices, int(state.raw_token)
    )
    np.testing.assert_allclose(state.belief, expected, atol=1e-6)
    np.testing.assert_array_equal(obs[:4], np.eye(4)[state.raw_token])
    np.testing.assert_array_equal(obs[4:], np.zeros(6))
    step = jax.jit(env.step)
    for action in range(env.num_actions):
        decision = reference.resolve_action(action, int(state.hidden_state), model)
        edges = decision.edge_transition_matrices
        np.testing.assert_allclose(env.kernel(action), edges, atol=1e-7)
        out = step(jax.random.key(action), state, action)
        token = int(out.state.raw_token)
        expected = condition_edge(expected, edges, token)
        np.testing.assert_allclose(out.state.belief, expected, atol=1e-6)
        np.testing.assert_array_equal(out.obs[:4], np.eye(4)[token])
        np.testing.assert_array_equal(out.obs[4:], reference.encode_action(action))
        event = TransitionEvent(
            action,
            int(state.hidden_state),
            int(out.state.hidden_state),
            int(state.raw_token),
            token,
        )
        assert out.reward == reference.reward(event, decision)[0]
        assert not out.terminated and out.truncated == (action == 8)
        state = out.state


def test_vectorized_step_samples_joint_edge_law():
    env = make_wing_env(strength=1.0)
    keys = jax.random.split(jax.random.key(0), 32768)
    _, state = env.reset(jax.random.key(1))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, None, None)))
    state = state._replace(hidden_state=jnp.int32(4))
    out = step(keys, state, 5)
    joint = out.state.raw_token * env.n_states + out.state.hidden_state
    expected = np.asarray(env.kernel(5))[:, 4, :].ravel()
    counts = np.bincount(joint, minlength=len(expected))
    np.testing.assert_allclose(counts / len(keys), expected, atol=0.014)
    assert not counts[expected == 0].any()


def test_local_kernel_and_reward_changes_are_independent():
    model = compose_hmm_factors([wing_model(), wing_model()])
    # A consumer can replace just the controlled table. Every action emits
    # token 3 and arrives at joint state (0, 2), regardless of source.
    kernels = np.zeros((9, 4, 9, 9))
    kernels[:, 3, :, 2] = 1
    for factor, reward in [(0, 1.0), (1, 0.0)]:
        task = replace(wing_task(model, rewarded_factors=(factor,)), kernels=kernels)
        env = JaxControlledHMMEnv(model, task, episode_length=1)
        _, state = env.reset(jax.random.key(1))
        out = env.step(jax.random.key(2), state, 4)
        assert out.state.raw_token == 3 and out.state.hidden_state == 2
        assert out.reward == reward
