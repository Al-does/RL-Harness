"""Fixed-layout parity with the independent NumPy simulator."""

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from envs.rocksample import (
    Action,
    Observation,
    RockSampleEnv,
    check_action,
    sensor_efficiency,
)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from envs.jax_gym import JaxGymEnv  # noqa: E402
from envs.rocksample.jax_env import JaxRockSampleEnv  # noqa: E402


def test_scripted_trajectory_matches_gym_and_exits_on_last_step():
    actions = [
        Action.WEST,
        Action.SAMPLE,
        Action.EAST,
        check_action(2),
        Action.SAMPLE,
        check_action(2),
        Action.SAMPLE,
        Action.EAST,
        Action.EAST,
        Action.EAST,
        Action.EAST,
    ]
    reference = RockSampleEnv({"episode_length": len(actions)})
    env = JaxRockSampleEnv.from_instance(episode_length=len(actions))
    expected, _ = reference.reset(seed=1)
    assert reference.rock_qualities[2]  # sample a good rock, then revisit it
    obs, state = jax.jit(env.reset)(jax.random.key(42))
    assert obs.shape == (env.obs_dim,) == reference.observation_space.shape
    assert env.num_actions == reference.action_space.n
    np.testing.assert_array_equal(obs, expected)
    # The random streams differ. Match qualities and check directly over a rock.
    state = state._replace(qualities=jnp.asarray(reference.rock_qualities))
    step = jax.jit(env.step)
    for i, action in enumerate(actions):
        out = step(jax.random.key(i), state, jnp.int32(action))
        state = out.state
        expected, reward, terminated, truncated, info = reference.step(action)
        np.testing.assert_array_equal(out.obs, expected)
        np.testing.assert_array_equal(state.qualities, reference.rock_qualities)
        assert out.reward == reward
        assert out.illegal == info["illegal_action"]
        assert out.terminated == terminated and out.truncated == truncated
    assert out.terminated and not out.truncated
    assert state.step == len(actions)


def test_batched_distance_sensor_and_pre_reset_truncation():
    env = JaxRockSampleEnv.from_instance(n=4, k=4, episode_length=1)
    keys = jax.random.split(jax.random.key(3), 8192)
    _, states = jax.jit(jax.vmap(env.reset))(keys)
    assert abs(float(states.qualities.mean()) - 0.5) < 0.02
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, None)))
    out = step(jax.random.split(jax.random.key(4), len(keys)), states, check_action(0))
    correct = (out.state.symbol == Observation.GOOD) == states.qualities[:, 0]
    distance = np.linalg.norm(np.subtract(env.instance.start, env.instance.rocks[0]))
    efficiency = sensor_efficiency(
        distance, env.instance.sensor_half_efficiency_distance
    )
    assert abs(float(correct.mean()) - (1 + efficiency) / 2) < 0.03
    assert out.truncated.all() and not out.terminated.any()
    assert (out.state.step == 1).all()
    assert (out.obs[:, -env.num_actions + check_action(0)] == 1).all()


def test_gym_adapter_seeding_and_episode_boundary():
    env = JaxGymEnv(JaxRockSampleEnv.from_instance(episode_length=2))
    check_env(env, skip_render_check=True)
    env.reset(seed=7)
    initial = env.state.qualities
    env.step(Action.NORTH)
    obs, _, terminated, truncated, _ = env.step(Action.SOUTH)
    assert not terminated and truncated and env.observation_space.contains(obs)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(Action.NORTH)
    env.reset(seed=7)
    np.testing.assert_array_equal(initial, env.state.qualities)
