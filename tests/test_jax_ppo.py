"""Device-side PPO with small inline environments and independent reference math."""

from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip("jax")
optax = pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

from learners.jax import (  # noqa: E402
    MLPActorCritic,
    ModelOutput,
    PPOConfig,
    collect_episodes,
    collect_streaming,
    evaluate_sequence,
    gae,
    initial_rollout,
    make_ppo,
)
from losses.jax import (  # noqa: E402
    Categorical,
    action_log_prob,
    linear_classifier,
    masked_mean,
    ppo_loss,
)


class Step(NamedTuple):
    obs: jax.Array
    state: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    label: jax.Array


class Counter:
    episode_length = 3

    def reset(self, key):
        return jnp.array([1.0], jnp.float32), jnp.int32(0)

    def step(self, key, state, action):
        t = state + 1
        obs = (t + 1).astype(jnp.float32)[None]
        return Step(
            obs,
            t,
            (action == 1).astype(jnp.float32),
            jnp.bool_(False),
            t == self.episode_length,
            state % 2,
        )


class Previous:
    """Cache a parameter-dependent encoding of the previous observation."""

    lookback = 1

    def init(self, key):
        return jnp.float32(1.0)

    def initial_memory(self, batch_size):
        return jnp.zeros(batch_size, jnp.float32)

    def step(self, params, memory, obs):
        x = obs[:, 0] * params
        value = memory + x
        return ModelOutput(jnp.stack([value, -value], -1), value), x


def test_gae_cuts_traces_and_separates_bootstrap_from_episode_end():
    # Row 0 terminates, row 1 truncates, row 2 hits a rollout boundary,
    # row 3 has a simultaneous termination/truncation then padding.
    terminated = jnp.array(
        [[True, False], [False, False], [False, False], [True, False]]
    )
    truncated = jnp.array(
        [[False, False], [True, False], [False, False], [True, False]]
    )
    valid = jnp.ones_like(terminated).at[3, 1].set(False)
    args = dict(
        reward=jnp.broadcast_to(jnp.array([1.0, 3.0]), (4, 2)),
        value=jnp.zeros((4, 2)),
        next_value=jnp.broadcast_to(jnp.array([8.0, 4.0]), (4, 2)),
        terminated=terminated,
        truncated=truncated,
        valid=valid,
        gamma=0.5,
        gae_lambda=0.8,
    )
    advantages, targets = gae(**args)
    np.testing.assert_allclose(advantages, [[1, 5], [5, 5], [7, 5], [1, 0]])
    np.testing.assert_allclose(advantages, targets)
    no_bootstrap, _ = gae(**args, bootstrap_truncations=False)
    np.testing.assert_allclose(no_bootstrap[:, 0], [1, 1, 7, 1])


def test_stream_rebuilds_memory_after_updates_and_bootstraps_before_reset():
    env, model = Counter(), Previous()
    key, first, second = jax.random.split(jax.random.key(7), 3)
    start = initial_rollout(env, model, key, 2)
    distribution = Categorical(temperature=3.0, epsilon=0.1)
    mid, rows = collect_streaming(env, model, 1.0, start, first, 2)
    np.testing.assert_array_equal(rows.value[0], [1, 3])
    np.testing.assert_array_equal(rows.next_value[0], [3, 5])
    end, rows = collect_streaming(
        env, model, 2.0, mid, second, 3, distribution=distribution
    )
    np.testing.assert_array_equal(rows.value[0], [10, 2, 6])
    np.testing.assert_array_equal(rows.next_value[0], [14, 6, 10])
    np.testing.assert_array_equal(rows.next_obs[0, :, 0], [4, 2, 3])
    np.testing.assert_array_equal(rows.episode_id[0], [0, 1, 1])
    np.testing.assert_array_equal(end.episode_return, rows.reward[:, 1:].sum(axis=1))
    np.testing.assert_array_equal(
        rows.episode_return[:, 0], mid.episode_return + rows.reward[:, 0]
    )
    obs = jnp.concatenate([mid.history.obs, rows.obs], axis=1)
    ids = jnp.concatenate([mid.history.episode_id, rows.episode_id], axis=1)
    output = evaluate_sequence(model, 2.0, obs, ids)
    replayed = action_log_prob(
        distribution.log_probs(output.logits[:, 1:]), rows.action
    )
    np.testing.assert_allclose(rows.log_prob, replayed, atol=1e-6)
    np.testing.assert_allclose(rows.value, output.value[:, 1:])

    ppo = make_ppo(env, model, PPOConfig(2, 2, num_epochs=1))
    _, metrics = jax.jit(lambda s: jax.lax.scan(ppo.update, s, None, length=4))(
        ppo.init(key)
    )
    np.testing.assert_allclose(metrics["approx_kl"], 0, atol=1e-6)


def test_episode_bootstrap_uses_final_memory_and_observation():
    for bootstrap, expected in [(True, 7), (False, 0)]:
        rows = collect_episodes(
            Counter(),
            Previous(),
            1.0,
            jax.random.key(7),
            2,
            3,
            bootstrap_truncations=bootstrap,
        )
        np.testing.assert_array_equal(rows.next_value[0], [3, 5, expected])
        np.testing.assert_array_equal(rows.episode_return[:, -1], rows.reward.sum(1))


def test_streaming_resets_only_rows_which_ended():
    class Mixed(Counter):
        def step(self, key, state, action):
            out = super().step(key, state, action)
            return out._replace(terminated=state == 1)

    env, model = Mixed(), Previous()
    key = jax.random.key(10)
    start = initial_rollout(env, model, key, 3)._replace(
        env_state=jnp.arange(3, dtype=jnp.int32),
        obs=jnp.array([[1.0], [2.0], [3.0]], dtype=jnp.float32),
    )
    end, rows = collect_streaming(env, model, 1.0, start, key, 1)
    np.testing.assert_array_equal(rows.next_value[:, 0], [3, 0, 7])
    np.testing.assert_array_equal(end.obs[:, 0], [2, 1, 1])
    np.testing.assert_array_equal(end.episode_id, [0, 1, 1])


def test_frozen_ppo_gradient_and_optax_step():
    # The first positive advantage and second negative advantage are clipped.
    logits = jnp.log(jnp.array([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]))
    values = jnp.array([4.0, 1.0, 0.0])

    def objective(p):
        return ppo_loss(
            jax.nn.log_softmax(p[0]),
            p[1],
            jnp.zeros(3, jnp.int32),
            jnp.full(3, jnp.log(0.5)),
            jnp.array([1.0, -1.0, 3.0]),
            jnp.zeros(3),
            jnp.ones(3, bool),
            clip_param=0.2,
            vf_coeff=0.5,
            vf_clip=10.0,
            entropy_coeff=0.0,
        )

    params = logits, values
    (loss, metrics), grads = jax.value_and_grad(objective, has_aux=True)(params)
    np.testing.assert_allclose(loss, (-1.2 + 0.8 - 3 + 0.5 * 11) / 3, rtol=1e-6)
    np.testing.assert_allclose(metrics["vf_loss"], 11 / 3)
    np.testing.assert_allclose(grads[0], [[0, 0], [0, 0], [-0.5, 0.5]])
    np.testing.assert_allclose(grads[1], [0, 1 / 3, 0])
    tx = optax.sgd(0.1)
    updates, _ = tx.update(grads, tx.init(params), params)
    updated = optax.apply_updates(params, updates)
    np.testing.assert_allclose(updated[0][2], logits[2] + jnp.array([0.05, -0.05]))


@pytest.mark.parametrize("collection", ["streaming", "episodes"])
def test_compiled_training_learns_and_resumes_exactly(collection):
    env, model = Counter(), MLPActorCritic(1, 2, (8,))
    config = PPOConfig(
        16,
        3,
        collection=collection,
        num_epochs=2,
        num_minibatches=2,
        gamma=0.0,
        entropy_coeff=0.0,
        learning_rate=0.02,
    )
    ppo = make_ppo(env, model, config)
    assert ppo.env_steps_per_update == 48
    initial = ppo.init(jax.random.PRNGKey(42))

    @jax.jit
    def chunk(state):
        return jax.lax.scan(ppo.update, state, None, length=4)

    mid, _ = chunk(initial)
    end, metrics = chunk(mid)
    uninterrupted, _ = jax.jit(lambda s: jax.lax.scan(ppo.update, s, None, length=8))(
        initial
    )
    for actual, expected in zip(
        jax.tree.leaves(end), jax.tree.leaves(uninterrupted), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert all(x.shape == (4,) and np.isfinite(x).all() for x in metrics.values())
    np.testing.assert_array_equal(metrics["episodes"], [16] * 4)
    np.testing.assert_array_equal(metrics["gradient_updates"], [4] * 4)
    assert metrics["reward_mean"][-1] > 0.85


def test_masked_heads_share_forward_and_skip_zero_weight():
    env, model = Counter(), MLPActorCritic(1, 2, (8,))
    config = PPOConfig(4, 3, collection="episodes", num_epochs=2, num_minibatches=2)
    key = jax.random.PRNGKey(42)
    tx = optax.sgd(0.1)
    base = make_ppo(env, model, config, optimizer=tx)

    def fail(rows):
        raise AssertionError("disabled target evaluated")

    disabled = linear_classifier("disabled", 0.0, 8, 2, fail)
    off = make_ppo(
        env, model, config, auxiliary=(disabled,), diagnostics=fail, optimizer=tx
    )
    baseline, base_metrics = jax.jit(base.update)(base.init(key))
    disabled_result = jax.jit(off.update)(off.init(key))
    for a, b in zip(
        jax.tree.leaves((baseline, base_metrics)),
        jax.tree.leaves(disabled_result),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    active = linear_classifier(
        "visible", 0.2, 8, 2, lambda rows: (rows.diagnostics, ~rows.truncated)
    )
    empty = linear_classifier(
        "empty", 0.1, 8, 2, lambda rows: (rows.diagnostics, rows.terminated)
    )
    ppo = make_ppo(
        env,
        model,
        config,
        auxiliary=(active, disabled, empty),
        diagnostics=lambda step: step.label,
        optimizer=tx,
    )
    initial = ppo.init(key)
    state, metrics = jax.jit(ppo.update)(initial)
    assert set(state.aux_params) == {"visible", "empty"}
    assert metrics["visible/count"] == 8
    assert metrics["visible/loss"] > 0
    assert metrics["empty/loss"] == 0
    assert not np.array_equal(
        state.params["encoder"][0][0], baseline.params["encoder"][0][0]
    )
    assert not np.array_equal(
        state.aux_params["visible"][0], initial.aux_params["visible"][0]
    )
    np.testing.assert_array_equal(
        state.aux_params["empty"][0], initial.aux_params["empty"][0]
    )
    assert masked_mean(jnp.array([jnp.nan, 2.0]), jnp.array([False, True])) == 2.0


def test_ppo_binding_accepts_typed_four_word_keys():
    with jax.legacy_prng_key("error"), jax.default_prng_impl("rbg"):
        ppo = make_ppo(Counter(), MLPActorCritic(1, 2, (8,)), PPOConfig(2, 3))
        state = ppo.init(jax.random.key(42))
        assert jax.random.key_data(state.key).shape == (4,)


def test_invalid_composition_fails_at_binding():
    env, model = Counter(), MLPActorCritic(1, 2, (8,))
    config = PPOConfig(2, 3, collection="episodes")
    with pytest.raises(ValueError, match="divisible"):
        PPOConfig(3, 3, num_minibatches=2)
    with pytest.raises(ValueError, match="episode_length"):
        make_ppo(env, model, PPOConfig(2, 4, collection="episodes"))
    with pytest.raises(ValueError, match="target and loss"):
        linear_classifier("missing", 1.0, 8, 2, None)
    wrong = linear_classifier("bad", 1.0, 8, 2, lambda r: (r.action, r.valid[:, 0]))
    with pytest.raises(ValueError, match="unique"):
        make_ppo(env, model, config, auxiliary=(wrong, wrong))
    with pytest.raises(ValueError, match="mask"):
        make_ppo(env, model, config, auxiliary=(wrong,))
