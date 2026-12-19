"""Device-side PPO with small inline environments and independent reference math."""

import json
from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip("jax")
optax = pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

from harness import RunContext  # noqa: E402
from harness.artifacts import RunArtifacts  # noqa: E402
from harness.jax_checkpoints import load_model_snapshot  # noqa: E402
from harness.jax_runner import run_jax  # noqa: E402
from learners.jax import (  # noqa: E402
    GRUActorCritic,
    MLPActorCritic,
    ModelOutput,
    PPOConfig,
    TransformerActorCritic,
    collect_episodes,
    collect_streaming,
    discounted_returns,
    evaluate_sequence,
    gae,
    initial_rollout,
    make_ppo,
)
from losses.jax import (  # noqa: E402
    Categorical,
    action_log_prob,
    clipped_policy_loss,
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


def test_monte_carlo_returns_cut_on_ends_and_padding():
    rewards = jnp.array([[1, 2, 4, 6, 8], [3, 2, jnp.nan, 2, 4]])
    valid = jnp.isfinite(rewards)
    terminated = jnp.zeros_like(valid).at[0, 1].set(True)
    truncated = jnp.zeros_like(valid).at[0, 2].set(True)
    returns = discounted_returns(rewards, terminated, truncated, gamma=0.5, valid=valid)
    np.testing.assert_allclose(returns, [[2, 2, 4, 10, 8], [4, 2, 0, 4, 4]])


def test_single_unit_gru_preserves_the_scalar_signal():
    model = GRUActorCritic(1, 2, hidden_size=1)
    params = model.init(jax.random.key(42))
    obs = jnp.array([[1.0], [-1.0]])
    output, memory = model.step(params, model.initial_memory(2), obs)
    np.testing.assert_array_equal(output.features, memory[:, -1])
    assert not np.array_equal(output.logits[0], output.logits[1])


def test_gru_applies_reset_to_recurrent_candidate_including_bias():
    model = GRUActorCritic(1, 2, hidden_size=2)
    params = model.init(jax.random.key(7))
    inputs, recurrent = params["blocks"][0]
    # Constant gates r=1/2, z=3/4. Both candidate projections have biases.
    inputs["w"] = jnp.zeros((2, 6))
    inputs["b"] = jnp.array([0, 0, np.log(3), np.log(3), 1, -1])
    recurrent["w"] = jnp.zeros((2, 6)).at[:, 4:].set(jnp.eye(2))
    recurrent["b"] = jnp.array([0, 0, 0, 0, -1, 2], jnp.float32)
    previous = jnp.array([[[0.2, 0.4]]])
    _, memory = model.step(params, previous, jnp.ones((1, 1)))
    expected = 0.75 * np.array([0.2, 0.4]) + 0.25 * np.tanh([0.6, 0.2])
    np.testing.assert_allclose(memory[0, 0], expected, atol=1e-6)


def test_gru_replays_each_episode_and_backpropagates_only_since_reset():
    model = GRUActorCritic(2, 3, hidden_size=5, n_layers=2)
    key, data = jax.random.split(jax.random.key(12))
    params = model.init(key)
    obs = jax.random.normal(data, (2, 5, 2))
    ids = jnp.array([[-1, 0, 0, 1, 1], [0, 0, 0, 0, 0]], jnp.int32)
    output = evaluate_sequence(model, params, obs, ids)
    assert output.features.shape == (2, 5, 5)
    assert output.value.shape == (2, 5)

    # A fresh two-step inference must reproduce the end of the reset row.
    memory = model.initial_memory(1)
    for t in (3, 4):
        step, memory = model.step(params, memory, obs[:1, t])
        np.testing.assert_allclose(step.logits, output.logits[:1, t], atol=1e-6)
        np.testing.assert_allclose(step.value, output.value[:1, t], atol=1e-6)

    def final_logit(inputs):
        return evaluate_sequence(model, params, inputs, ids).logits[:, -1, 0].sum()

    grad = jax.grad(final_logit)(obs)
    np.testing.assert_array_equal(grad[0, :3], 0)
    assert np.linalg.norm(grad[0, 3]) > 0
    assert np.linalg.norm(grad[1, 0]) > 0


def test_masked_policy_surrogate_excludes_padding_from_gradients_and_metrics():
    logits = jnp.log(jnp.array([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.1, 0.9]]))

    def objective(x, valid):
        return clipped_policy_loss(
            jax.nn.log_softmax(x),
            jnp.zeros(4, jnp.int32),
            jnp.log(jnp.array([0.5, 0.5, 0.5, 0.0])),
            jnp.array([1.0, -1.0, 3.0, jnp.nan]),
            valid,
            clip_param=0.2,
            entropy_coeff=0.0,
        )

    valid = jnp.arange(4) < 3
    (loss, metrics), grad = jax.value_and_grad(objective, has_aux=True)(logits, valid)
    np.testing.assert_allclose(loss, (-1.2 + 0.8 - 3) / 3, rtol=1e-6)
    np.testing.assert_allclose(grad, [[0, 0], [0, 0], [-0.5, 0.5], [0, 0]])
    np.testing.assert_allclose(metrics["clip_fraction"], 2 / 3)
    np.testing.assert_allclose(metrics["approx_kl"], -np.log(1.8 * 0.2) / 3, rtol=1e-6)
    entropy = -(0.9 * np.log(0.9) + 0.1 * np.log(0.1))
    np.testing.assert_allclose(metrics["entropy"], (2 * entropy + np.log(2)) / 3)
    empty_loss, empty = objective(logits, jnp.zeros_like(valid))
    assert empty_loss == 0 and all(x == 0 for x in empty.values())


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


def test_critic_free_update_matches_full_batch_policy_gradient():
    model = MLPActorCritic(1, 2, hidden_sizes=(), with_value=False)
    config = PPOConfig(
        4,
        3,
        collection="episodes",
        critic_free=True,
        num_epochs=1,
        gamma=0.5,
        entropy_coeff=0.1,
    )
    distribution = Categorical(temperature=2.0, epsilon=0.25)
    ppo = make_ppo(
        Counter(), model, config, distribution=distribution, optimizer=optax.sgd(0.2)
    )
    initial = ppo.init(jax.random.key(42))
    weights = jnp.array([[0.3, -0.3]])
    bias = jnp.array([0.1, -0.1])
    initial = initial._replace(params={"encoder": (), "policy": (weights, bias)})
    collect_key = jax.random.split(initial.key, 3)[1]
    rows = collect_episodes(
        Counter(), model, initial.params, collect_key, 4, 3, distribution=distribution
    )
    assert rows.value is None and rows.next_value is None

    # One full-batch step has unit ratios, so the gradient equals REINFORCE.
    returns = np.array(rows.reward)
    returns[:, 1] += 0.5 * returns[:, 2]
    returns[:, 0] += 0.5 * returns[:, 1]
    advantage = (returns - returns.mean()) / max(returns.std(), 1e-4)

    def reference(w, b):
        policy = jax.nn.softmax((rows.obs @ w + b) / 2)
        behavior = 0.75 * policy + 0.25 / 2
        prob = jnp.take_along_axis(behavior, rows.action[..., None], axis=-1)[..., 0]
        entropy = -(policy * jnp.log(policy)).sum(-1)
        return -(advantage * jnp.log(prob) + 0.1 * entropy).mean(), entropy.mean()

    (dw, db), entropy = jax.grad(reference, argnums=(0, 1), has_aux=True)(weights, bias)
    state, metrics = jax.jit(ppo.update)(initial)
    np.testing.assert_allclose(metrics["entropy"], entropy, atol=1e-6)
    np.testing.assert_allclose(metrics["approx_kl"], 0, atol=1e-6)
    new_weights, new_bias = state.params["policy"]
    np.testing.assert_allclose(new_weights, weights - 0.2 * dw, atol=1e-6)
    np.testing.assert_allclose(new_bias, bias - 0.2 * db, atol=1e-6)


def test_critic_free_gru_run_and_snapshot_activations(tmp_path):
    context = RunContext(
        tmp_path, tmp_path / "results", tmp_path / "artifacts", smoke=True
    )
    model = GRUActorCritic(1, 2, hidden_size=8, n_layers=2, with_value=False)
    config = PPOConfig(
        4, 3, collection="episodes", critic_free=True, num_epochs=2, num_minibatches=2
    )
    ppo = make_ppo(Counter(), model, config)
    result = run_jax(
        context,
        init=ppo.init,
        update=ppo.update,
        env_steps_per_update=ppo.env_steps_per_update,
        target_env_steps=24,
        chunk_size=2,
        model_snapshot=lambda state: state.params,
    )
    assert result.updates == 2 and result.state.rollout is None
    assert "value" not in result.state.params
    assert all(
        jax.tree_util.DictKey("value") not in path
        for path, _ in jax.tree.leaves_with_path(result.state.opt_state)
    )
    lines = RunArtifacts.from_context(context).metrics_path.read_text().splitlines()
    for line in lines:
        metrics = json.loads(line)
        assert metrics["episodes"] == 4 and metrics["gradient_updates"] == 4
        assert "vf_loss" not in metrics and np.isfinite(metrics["loss"])

    obs = jnp.arange(1, 4, dtype=jnp.float32).reshape(1, 3, 1)
    ids = jnp.zeros((1, 3), jnp.int32)
    template = model.init(jax.random.key(0))
    initial, final = [
        load_model_snapshot(path, template) for path in result.checkpoints
    ]
    assert not np.array_equal(initial["blocks"][0][1]["w"], final["blocks"][0][1]["w"])
    output = evaluate_sequence(model, final, obs, ids)
    assert output.value is None and output.features.shape == (1, 3, 8)
    expected = evaluate_sequence(model, result.state.params, obs, ids)
    np.testing.assert_array_equal(output.features, expected.features)


def test_gru_and_policy_only_binding_contracts():
    gru = GRUActorCritic(1, 2, 4)
    policy = TransformerActorCritic(1, 2, d_model=8, n_layers=1, with_value=False)
    with pytest.raises(ValueError, match="complete episodes"):
        make_ppo(Counter(), gru, PPOConfig(2, 3))
    with pytest.raises(ValueError, match="complete episodes"):
        PPOConfig(2, 3, critic_free=True)
    actor = PPOConfig(2, 3, collection="episodes", critic_free=True)
    critic = PPOConfig(2, 3, collection="episodes")
    with pytest.raises(ValueError, match="critic_free"):
        make_ppo(Counter(), gru, actor)
    with pytest.raises(ValueError, match="critic_free"):
        make_ppo(Counter(), policy, critic)
    make_ppo(Counter(), gru, critic)
    make_ppo(Counter(), policy, actor)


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
