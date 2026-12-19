"""Discrete SAC objectives, causal replay and full runner continuation on CPU."""

import json
from dataclasses import asdict, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from harness import RunContext
from harness.artifacts import RunArtifacts
from harness.jax_runner import run_jax
from learners.jax import GRUActorCritic, MLPActorCritic, ModelOutput
from learners.jax.sac import EpisodeReplay, SACConfig, make_sac
from losses.jax import AuxiliaryLoss, Categorical, linear_classifier
from losses.jax.sac import actor_loss, alpha_loss, critic_loss, critic_targets


def test_discrete_expectation_gradients_and_action_regression():
    probabilities = jnp.array([[[1.0, 0.0], [0.25, 0.75]]])
    logs = jnp.log(probabilities)
    q1 = jnp.array([[[3.0, 6.0], [2.0, 8.0]]])
    q2 = jnp.array([[[4.0, 5.0], [5.0, 4.0]]])
    entropy = -(0.25 * np.log(0.25) + 0.75 * np.log(0.75))
    soft_value = 0.25 * 2 + 0.75 * 4 + 0.3 * entropy
    reward = jnp.array([[1.0, 2.0]])

    def targets(policy, critic):
        return critic_targets(reward, policy, critic, q2, gamma=0.5, alpha=0.3)

    np.testing.assert_allclose(targets(logs, q1), [[1 + 0.5 * soft_value, 2]])
    window_targets = critic_targets(
        reward,
        logs,
        q1,
        q2,
        gamma=0.5,
        alpha=0.3,
        successor_indices=jnp.array([[1, 0]]),
        bootstrap=jnp.array([[False, True]]),
    )
    np.testing.assert_allclose(window_targets, [[1, 2 + 0.5 * 3]])
    for grad in jax.grad(lambda p, q: targets(p, q).sum(), (0, 1))(logs, q1):
        np.testing.assert_array_equal(grad, 0)
    loss, metrics = actor_loss(logs, q1, q2, 0.3)
    np.testing.assert_allclose(loss, -(3 + soft_value) / 2)
    np.testing.assert_allclose(metrics["policy_entropy"], entropy / 2)
    grad = jax.grad(lambda q: actor_loss(logs, q, q2, 0.3)[0])(q1)
    np.testing.assert_array_equal(grad, 0)
    assert jax.grad(alpha_loss)(0.0, 0.1, 0.2) < 0
    assert jax.grad(alpha_loss)(0.0, 0.3, 0.2) > 0
    actions = jnp.array([[0, 1]])
    loss = critic_loss(q1, q2, actions, reward, q_scale=0.5)
    assert loss == (2.5**2 + 7**2 + 3.5**2 + 3**2) / 2


class Step(NamedTuple):
    obs: jax.Array
    state: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array


class Counter:
    episode_length = 2
    num_actions = 2

    def __init__(self, terminate=False):
        self.terminate = terminate

    def reset(self, key):
        return jnp.ones(1, jnp.float32), jnp.int32(0)

    def step(self, key, state, action):
        t = state + 1
        done = t == self.episode_length
        return Step(
            jnp.float32(t + 1)[None], t, jnp.float32(1), done & self.terminate, done
        )


class VariableCounter:
    """Odd episode lengths terminate and even lengths hit a time limit."""

    def reset(self, key):
        length = jax.random.randint(key, (), 1, 4, dtype=jnp.int32)
        return jnp.ones(1, jnp.float32), jnp.stack((jnp.int32(0), length))

    def step(self, key, state, action):
        t, length = state.at[0].add(1)
        done = t == length
        return Step(
            jnp.float32(t + 1)[None],
            jnp.stack((t, length)),
            jnp.float32(1),
            done & (length % 2 == 1),
            done & (length % 2 == 0),
        )


class Cumulative:
    """Both actions predict the same weighted cumulative observation."""

    lookback = 2

    def init(self, key):
        return jnp.float32(1.0)

    def initial_memory(self, batch_size):
        return jnp.zeros(batch_size, jnp.float32)

    def step(self, params, memory, obs):
        total = memory + obs[:, 0]
        score = total * params
        return ModelOutput(jnp.stack((score, score), -1), -score), total


class CumulativePolicy(Cumulative):
    def step(self, params, memory, obs):
        total = memory + obs[:, 0]
        logits = jnp.stack((total * params, jnp.zeros_like(total)), -1)
        return ModelOutput(logits, None), total


@pytest.mark.parametrize(
    "bootstrap,terminate", [(False, False), (True, False), (True, True)]
)
def test_fixed_alpha_causal_bootstrap_and_update_order(bootstrap, terminate):
    model = Cumulative()
    config = SACConfig(
        num_envs=1,
        num_steps=2,
        replay_capacity=1,
        batch_size=1,
        gradient_steps=1,
        gamma=0.5,
        tau=0.25,
        q_scale=0.5,
        alpha=0,
        bootstrap_truncations=bootstrap,
    )
    sac = make_sac(
        Counter(terminate), model, model, config, critic_optimizer=optax.sgd(0.1)
    )
    state, metrics = jax.jit(sac.update)(sac.init(jax.random.key(7)))
    # Prefix sums 1, 3, 6 predict Q = 2, 6, 12. Scaled TD targets are 2
    # and either 3.5 (pre-reset bootstrap) or 0.5 (finite horizon/terminal).
    error = 3 - (3.5 if bootstrap and not terminate else 0.5)
    updated = 1 - 0.1 * (-1 + 3 * error)
    np.testing.assert_allclose(metrics["critic_loss"], 1 + error**2)
    np.testing.assert_allclose(state.critics, updated)
    np.testing.assert_allclose(state.targets, 0.75 + 0.25 * updated)
    np.testing.assert_allclose(metrics["actor_loss"], -4 * updated)
    assert state.log_alpha is state.alpha_opt is None
    assert metrics["alpha"] == 0


def test_fixed_positive_alpha_uses_policy_temperature_on_action_rows_only():
    actor = MLPActorCritic(1, 2, hidden_sizes=())
    config = SACConfig(1, 2, 1, 1, 1, alpha=0.2, bootstrap_truncations=True)
    sac = make_sac(
        Counter(),
        actor,
        Cumulative(),
        config,
        distribution=Categorical(temperature=2.0),
        actor_optimizer=optax.sgd(0.1),
    )
    initial = sac.init(jax.random.key(3))
    params = dict(initial.params, policy=(jnp.array([[2.0, 0.0]]), jnp.zeros(2)))
    state, metrics = jax.jit(sac.update)(initial._replace(params=params))
    # Only the two decisions contribute, excluding the final bootstrap row.
    logits = np.array([1.0, 2.0])
    p = 1 / (1 + np.exp(-logits))
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p)).mean()
    np.testing.assert_allclose(metrics["policy_entropy"], entropy, atol=1e-6)
    np.testing.assert_allclose(metrics["alpha"], 0.2)
    # Equal Q values leave only the entropy gradient on the actor.
    assert state.params["policy"][0][0, 0] < 2
    assert state.log_alpha is state.alpha_opt is None


@pytest.mark.parametrize(
    "bootstrap,terminate", [(False, False), (True, False), (True, True)]
)
def test_streaming_causal_targets_across_resets_and_window_cuts(bootstrap, terminate):
    config = SACConfig(1, 3, 1, 1, 1, gamma=0.5, bootstrap_truncations=bootstrap)
    sac = make_sac(
        Counter(terminate),
        CumulativePolicy(),
        Cumulative(),
        config,
        collection="streaming",
        actor_optimizer=optax.set_to_zero(),
        critic_optimizer=optax.set_to_zero(),
    )
    update = jax.jit(sac.update)
    state = sac.init(jax.random.key(7))
    # Each episode has decision prefix sums 1 and 3, then a pre-reset sum of 6.
    # The third transition cuts a live episode. The second window must recover
    # its missing prefix even though insertion has overwritten the first window.
    final = 6 if bootstrap and not terminate else 0
    for count, decisions, successors in (
        (1, [1, 3, 1], [3, final, 3]),
        (2, [3, 1, 3], [final, 3, final]),
    ):
        state, metrics = update(state)
        assert metrics["episodes"] == count
        assert metrics["episode_return_sum"] == count * 2
        assert metrics["episode_return_mean"] == 2
        targets = 1 + 0.5 * np.array(successors)
        error = np.mean(np.square(decisions - targets))
        np.testing.assert_allclose(metrics["critic_loss"], 2 * error)
        np.testing.assert_allclose(metrics["actor_loss"], -np.mean(decisions))
        probs = 1 / (1 + np.exp(-np.array(decisions)))
        entropy = -(probs * np.log(probs) + (1 - probs) * np.log(1 - probs))
        np.testing.assert_allclose(metrics["policy_entropy"], entropy.mean(), atol=1e-6)


def test_episode_replay_samples_only_written_rows_and_wraps_in_lockstep():
    data = jnp.zeros((3, 2), jnp.int32)
    replay = EpisodeReplay((data, data), jnp.int32(0), jnp.int32(0))
    first = jnp.arange(1, 5).reshape(2, 2)
    replay = replay.insert((first, -first))
    rows, negatives = replay.sample(jax.random.key(1), 32)
    np.testing.assert_array_equal(rows, -negatives)
    assert np.all(np.isin(rows[:, 0], [1, 3]))
    replay = replay.insert((first + 4, -first - 4))
    assert replay.position == 1 and replay.size == 3
    np.testing.assert_array_equal(replay.data[0], [[7, 8], [3, 4], [5, 6]])
    np.testing.assert_array_equal(replay.data[0], -replay.data[1])


@pytest.mark.parametrize("collection,steps", [("episodes", 2), ("streaming", 4)])
def test_auxiliary_actor_uses_pre_reset_targets_and_excludes_prefix(collection, steps):
    head = AuxiliaryLoss(
        name="predict",
        weight=0.2,
        init=lambda key: jnp.float32(0.5),
        predict=lambda scale, output: scale * output.logits[..., 0],
        target=lambda rows: (rows.next_obs[..., 0], rows.obs[..., 0] == 2),
        loss=lambda prediction, target: (prediction - target) ** 2,
    )
    config = SACConfig(1, steps, 1, 1, 1)

    def train(auxiliary):
        learner = make_sac(
            Counter(), Cumulative(), Cumulative(), config,
            collection=collection, auxiliary=auxiliary, actor_optimizer=optax.sgd(0.1),
        )
        state, metrics = jax.jit(learner.update)(learner.init(jax.random.key(42)))
        return (state.learner if collection == "streaming" else state), metrics

    baseline, stats = train((replace(head, weight=0),))
    assert "predict/loss" not in stats
    assert baseline.params == 1
    state, stats = train((head,))
    # Each selected row predicts 0.5 * (1 + 2) against 3 before reset.
    # Equal action values give zero policy gradient. Only the head pushes the actor.
    assert stats["predict/count"] == steps // 2
    np.testing.assert_allclose(stats["predict/loss"], 2.25)
    np.testing.assert_allclose(state.params, 1.09)
    np.testing.assert_allclose(state.actor_opt.aux_params["predict"], 0.68)
    np.testing.assert_array_equal(state.critics, baseline.critics)
    np.testing.assert_array_equal(state.targets, baseline.targets)


# Exercise each replay and optimizer structure once. The actor test above
# checks the effect of enabling a head in both collectors.
@pytest.mark.parametrize("collection", ["episodes", "streaming"])
def test_run_jax_exact_resume_with_learned_alpha_and_packed_replay(tmp_path, collection):
    streaming = collection == "streaming"
    model = MLPActorCritic(1, 2, hidden_sizes=(4,), with_value=False)
    config = SACConfig(
        num_envs=2,
        num_steps=2,
        replay_capacity=5,
        batch_size=4,
        gradient_steps=3,
        alpha=0.2,
        target_entropy=0.3,
        bootstrap_truncations=streaming,
    )
    head = linear_classifier(
        "predict", 0.1, 4, 2,
        lambda rows: ((rows.next_obs[..., 0] == 3).astype(jnp.int32), rows.valid),
    )
    sac = make_sac(
        VariableCounter() if streaming else Counter(),
        model,
        Cumulative() if streaming else model,
        config,
        auxiliary=(head,) if streaming else (),
        collection=collection,
        distribution=Categorical(temperature=1.5),
        pack_replay=lambda b: b._replace(obs=b.obs.astype(jnp.uint8)),
        unpack_replay=lambda b: b._replace(obs=b.obs.astype(jnp.float32)),
    )
    assert sac.env_steps_per_update == 4

    def train(name, steps, chunk_size, resume_from=None):
        root = tmp_path / name
        context = RunContext(
            root,
            root / "results",
            root / "artifacts",
            smoke=True,
            upload_artifacts=False,
            resume_from=resume_from,
        )
        result = run_jax(
            context,
            init=sac.init,
            update=sac.update,
            target_env_steps=steps,
            env_steps_per_update=sac.env_steps_per_update,
            chunk_size=chunk_size,
            metadata=dict(asdict(config), collection=collection),
            model_snapshot=lambda state: state.params,
        )
        path = RunArtifacts.from_context(context).metrics_path
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["recorded_at"]
        return result, rows

    full, rows = train("full", 20, 4)
    partial, before = train("partial", 12, 2)
    resumed, after = train("resumed", 20, 3, partial.checkpoints[-1])
    assert before + after == rows
    assert [row["replay_size"] for row in rows] == [2, 4, 5, 5, 5]
    assert all(row["gradient_updates"] == 3 for row in rows)
    assert resumed.updates == 5 and resumed.env_steps == 20
    learner = resumed.state.learner if streaming else resumed.state
    assert learner.replay.data.obs.dtype == jnp.uint8
    assert learner.log_alpha < np.log(config.alpha)
    if streaming:
        assert "predict" in learner.actor_opt.aux_params
        rollout = resumed.state.rollout
        completed = sum(row["episode_return_sum"] for row in rows)
        assert completed + rollout.episode_return.sum() == 20
        assert np.any(partial.state.rollout.episode_return > 0)
        windows = learner.replay.data
        np.testing.assert_array_equal(windows.next_obs, windows.obs + 1)
        np.testing.assert_array_equal(
            windows.episode_id[:, 1] - windows.episode_id[:, 0],
            windows.obs[:, 1, 0] == 1,
        )
        # The memoryless actor still retains the critic's raw history.
        assert windows.history.obs.shape == (5, 2, 1)
        assert learner.replay.position == 0
    else:
        assert learner.replay.data.final_obs is None
        assert not np.array_equal(
            learner.critics[0]["policy"][0], learner.critics[1]["policy"][0]
        )
    assert jax.tree.structure(resumed.state) == jax.tree.structure(full.state)
    for actual, expected in zip(
        jax.tree.leaves(resumed.state), jax.tree.leaves(full.state), strict=True
    ):
        if jnp.issubdtype(actual.dtype, jax.dtypes.prng_key):
            actual, expected = (
                jax.random.key_data(actual),
                jax.random.key_data(expected),
            )
        np.testing.assert_array_equal(actual, expected)


def test_streaming_rejects_unbounded_history_at_binding():
    mlp = MLPActorCritic(1, 2)
    gru = GRUActorCritic(1, 2, 4)
    config = SACConfig(1, 2, 1, 1, 1)
    for actor, critic in ((mlp, gru), (gru, mlp)):
        with pytest.raises(ValueError, match="lookback"):
            make_sac(Counter(), actor, critic, config, collection="streaming")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"replay_capacity": 1},
        {"gradient_steps": 0},
        {"alpha": -0.1},
        {"target_entropy": 0.3},
        {"alpha": 0.2, "target_entropy": np.nan},
        {"q_scale": 0.0},
        {"tau": 1.1},
    ],
)
def test_invalid_sac_settings(kwargs):
    with pytest.raises(ValueError):
        replace(SACConfig(2, 2, 2, 1, 1), **kwargs)
