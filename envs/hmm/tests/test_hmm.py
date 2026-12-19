"""Behavioral checkpoints for the public finite-HMM API."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from envs.hmm import (
    ActionDecision,
    BeliefTracker,
    FactorCoupling,
    HMMEnv,
    HMMModel,
    TransitionEvent,
    compose_hmm_factors,
    condition_edge,
    factor_marginals,
    factored_model,
    measure,
    predict,
    product_distribution,
)


FULL_DIAGNOSTICS = {
    "state": True,
    "belief": True,
    "raw_belief": True,
    "tokens": True,
    "rewards": True,
    "transitions": True,
}


def tiny_model_factory() -> HMMModel:
    """Top-level factory used to exercise import-path construction."""

    return HMMModel(
        initial_distribution=np.array([0.75, 0.25]),
        transition_matrix=np.array([[0.8, 0.2], [0.1, 0.9]]),
        emission_matrix=np.array([[0.9, 0.1], [0.2, 0.8]]),
    )


def other_tiny_model_factory() -> HMMModel:
    """A distinct factor for composition and import-path tests."""

    return HMMModel(
        initial_distribution=np.array([0.4, 0.6]),
        transition_matrix=np.array([[0.6, 0.4], [0.3, 0.7]]),
        emission_matrix=np.array([[0.7, 0.3], [0.1, 0.9]]),
    )


class InlineGuessTask:
    """Minimal top-level task used by the generic environment integration."""

    requires_belief = False

    def __init__(self, *, model: HMMModel) -> None:
        self.action_space = gym.spaces.Discrete(model.n_states)
        self.action_observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(model.n_states,),
            dtype=np.float32,
        )

    def reset(self) -> None:
        pass

    def resolve_action(
        self,
        action: int,
        state: int,
        model: HMMModel,
    ) -> ActionDecision:
        del state
        guess = int(action)
        if not self.action_space.contains(guess):
            raise ValueError("guess is outside the action space")
        return ActionDecision(
            requested_action=guess,
            executed_action=guess,
            transition_matrix=model.transition_matrix,
        )

    def reward(
        self,
        event: TransitionEvent,
        decision: ActionDecision,
    ) -> tuple[float, dict[str, float]]:
        reward = float(decision.executed_action == event.state_before)
        return reward, {"pre_transition_accuracy": reward}

    def encode_action(self, executed_action: int) -> np.ndarray:
        encoded = np.zeros(self.action_space.n, dtype=np.float32)
        encoded[int(executed_action)] = 1.0
        return encoded


@pytest.fixture
def make_env() -> Callable[..., HMMEnv]:
    """Construct the one inline HMM integration used by this module."""

    def make(
        *,
        delay: int = 1,
        observation: dict[str, Any] | None = None,
        diagnostics: dict[str, bool] | None = None,
        episode_length: int = 256,
        randomize_first_episode_length: bool = False,
        seed: int | None = None,
    ) -> HMMEnv:
        config: dict[str, Any] = {
            "model": {"factory": f"{__name__}:tiny_model_factory"},
            "task": {"class": f"{__name__}:InlineGuessTask"},
            "delay": delay,
            "episode_length": episode_length,
            "randomize_first_episode_length": randomize_first_episode_length,
            "seed": seed,
        }
        if observation is not None:
            config["observation"] = observation
        if diagnostics is not None:
            config["diagnostics"] = diagnostics
        return HMMEnv(config)

    return make


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initial_distribution", np.array([0.4, 0.4])),
        (
            "transition_matrix",
            np.array([[0.8, 0.3], [0.1, 0.9]]),
        ),
        (
            "emission_matrix",
            np.array([[0.9, 0.2], [0.2, 0.8]]),
        ),
    ],
)
def test_model_rejects_non_stochastic_probabilities(field, value):
    values = {
        "initial_distribution": np.array([0.5, 0.5]),
        "transition_matrix": np.array([[0.8, 0.2], [0.1, 0.9]]),
        "emission_matrix": np.array([[0.9, 0.1], [0.2, 0.8]]),
    }
    values[field] = value
    with pytest.raises(ValueError, match=field):
        HMMModel(**values)


def test_model_owns_immutable_probability_copies():
    initial = np.array([1.0, 0.0])
    transition = np.eye(2)
    emission = np.eye(2)
    model = HMMModel(
        initial_distribution=initial,
        transition_matrix=transition,
        emission_matrix=emission,
    )

    initial[:] = [0.0, 1.0]
    transition[0] = [0.0, 1.0]
    emission[0] = [0.0, 1.0]
    np.testing.assert_array_equal(model.initial_distribution, [1.0, 0.0])
    np.testing.assert_array_equal(model.transition_matrix, np.eye(2))
    np.testing.assert_array_equal(model.emission_matrix, np.eye(2))

    for probabilities in (
        model.initial_distribution,
        model.transition_matrix,
        model.emission_matrix,
    ):
        with pytest.raises(ValueError):
            probabilities.flat[0] = 0.0


def test_independent_factor_factory_is_exact_cartesian_product():
    first = tiny_model_factory()
    second = other_tiny_model_factory()
    model = compose_hmm_factors([first, second])

    assert model.n_states == 4
    assert model.n_tokens == 4
    np.testing.assert_allclose(
        model.initial_distribution,
        np.kron(first.initial_distribution, second.initial_distribution),
    )
    np.testing.assert_allclose(
        model.transition_matrix,
        np.kron(first.transition_matrix, second.transition_matrix),
    )
    np.testing.assert_allclose(
        model.emission_matrix,
        np.kron(first.emission_matrix, second.emission_matrix),
    )


def test_factor_factory_can_merge_subtoken_tuples_into_one_token():
    first = HMMModel(
        initial_distribution=np.array([1.0]),
        transition_matrix=np.ones((1, 1)),
        emission_matrix=np.array([[0.25, 0.75]]),
    )
    second = HMMModel(
        initial_distribution=np.array([1.0]),
        transition_matrix=np.ones((1, 1)),
        emission_matrix=np.array([[0.6, 0.4]]),
    )
    # XOR-like deterministic composition: equal subtokens map to zero.
    model = compose_hmm_factors(
        [first, second],
        token_map=[[0, 1], [1, 0]],
    )

    np.testing.assert_allclose(
        model.emission_matrix,
        [[0.25 * 0.6 + 0.75 * 0.4, 0.25 * 0.4 + 0.75 * 0.6]],
    )


def test_directional_coupling_interpolates_child_dynamics():
    parent = tiny_model_factory()
    child = other_tiny_model_factory()
    conditional = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ]
    )
    independent = compose_hmm_factors(
        [parent, child],
        couplings=[
            FactorCoupling(
                parent=0,
                child=1,
                transition_matrices=conditional,
                strength=0.0,
            )
        ],
    )
    coupled = compose_hmm_factors(
        [parent, child],
        couplings=[
            {
                "parent": 0,
                "child": 1,
                "transition_matrices": conditional,
                "strength": 1.0,
            }
        ],
    )
    halfway = compose_hmm_factors(
        [parent, child],
        couplings=[
            {
                "parent": 0,
                "child": 1,
                "transition_matrices": conditional,
                "strength": 0.5,
            }
        ],
    )

    np.testing.assert_allclose(
        independent.transition_matrix,
        np.kron(parent.transition_matrix, child.transition_matrix),
    )
    # Source (parent=0, child=0), destination (parent=1, child=1).
    expected_coupled = parent.transition_matrix[0, 1] * conditional[1, 0, 1]
    assert coupled.transition_matrix[0, 3] == pytest.approx(expected_coupled)
    np.testing.assert_allclose(
        halfway.transition_matrix,
        0.5 * independent.transition_matrix + 0.5 * coupled.transition_matrix,
    )
    np.testing.assert_allclose(coupled.transition_matrix.sum(axis=1), 1.0)


def test_factored_import_path_factory_and_probability_helpers():
    model = factored_model(
        factors=[
            {"factory": f"{__name__}:tiny_model_factory"},
            {"factory": f"{__name__}:other_tiny_model_factory"},
        ]
    )
    joint = np.stack(
        [
            model.initial_distribution,
            np.array([0.1, 0.2, 0.3, 0.4]),
        ]
    )
    marginals = factor_marginals(joint, (2, 2))

    np.testing.assert_allclose(marginals[0][1], [0.3, 0.7])
    np.testing.assert_allclose(marginals[1][1], [0.4, 0.6])
    np.testing.assert_allclose(
        product_distribution(marginals)[0],
        model.initial_distribution,
    )


def test_factored_factory_rejects_invalid_graph_and_mapping():
    factors = [tiny_model_factory(), other_tiny_model_factory()]
    conditional = np.repeat(np.eye(2)[None, :, :], 2, axis=0)

    with pytest.raises(TypeError, match="parent must be an integer"):
        FactorCoupling(
            parent=0.5,
            child=1,
            transition_matrices=conditional,
        )
    with pytest.raises(ValueError, match="parent index < child index"):
        compose_hmm_factors(
            factors,
            couplings=[
                {
                    "parent": 1,
                    "child": 0,
                    "transition_matrices": conditional,
                }
            ],
        )
    with pytest.raises(ValueError, match="contiguous"):
        compose_hmm_factors(factors, token_map=[[0, 2], [2, 0]])


def test_belief_tracker_delay_zero_order_is_predict_then_measure():
    model = tiny_model_factory()
    tracker = BeliefTracker(model.initial_distribution)
    tracker.reset(0, likelihood=model.emission_matrix)
    tracker.predict(model.transition_matrix)
    tracker.measure(1, model.emission_matrix)

    expected = measure(
        predict(
            measure(
                model.initial_distribution,
                model.emission_matrix,
                0,
            ),
            model.transition_matrix,
        ),
        model.emission_matrix,
        1,
    )
    np.testing.assert_allclose(tracker.belief, expected)


def test_belief_tracker_delay_one_order_is_measure_then_predict():
    model = tiny_model_factory()
    tracker = BeliefTracker(model.initial_distribution)
    tracker.reset()
    tracker.measure(0, model.emission_matrix)
    tracker.predict(model.transition_matrix)

    expected = predict(
        measure(
            model.initial_distribution,
            model.emission_matrix,
            0,
        ),
        model.transition_matrix,
    )
    np.testing.assert_allclose(tracker.belief, expected)


def test_env_reset_and_step_have_explicit_timing(make_env):
    env = make_env(diagnostics=FULL_DIAGNOSTICS)
    observation, reset_info = env.reset(seed=17)
    np.testing.assert_array_equal(observation, np.zeros(4, dtype=np.float32))
    assert reset_info["decision_step"] == 0
    assert reset_info["visible_token_current"] is None

    state_before = reset_info["state_current"]
    raw_token_before = reset_info["raw_token_current"]
    observation, reward, terminated, truncated, info = env.step(state_before)

    assert not terminated and not truncated
    assert reward == 1.0
    assert info["reward_components"] == {"pre_transition_accuracy": 1.0}
    assert info["transition_step"] == 0
    assert info["decision_step"] == 1
    assert info["state_before"] == state_before
    assert info["state_after"] == info["state_current"]
    assert info["raw_token_before"] == raw_token_before
    assert info["raw_token_after"] == info["raw_token_current"]
    assert info["visible_source_token"] == raw_token_before
    assert np.argmax(observation[:2]) == info["visible_token_current"]
    assert np.argmax(observation[2:]) == state_before
    np.testing.assert_allclose(
        info["original_transition_matrix"],
        tiny_model_factory().transition_matrix,
    )
    np.testing.assert_allclose(
        info["executed_transition_matrix"],
        info["original_transition_matrix"],
    )


def test_env_is_deterministic_given_reset_seed(make_env):
    def trace() -> list[tuple[int, int, int | None, float]]:
        env = make_env(diagnostics=FULL_DIAGNOSTICS)
        _, info = env.reset(seed=29)
        output = []
        for step in range(100):
            _, reward, _, _, info = env.step(step % 2)
            output.append(
                (
                    info["state_current"],
                    info["raw_token_current"],
                    info["visible_token_current"],
                    reward,
                )
            )
        return output

    assert trace() == trace()


def test_only_first_episode_length_can_be_randomized(make_env):
    episode_length = 31
    env = make_env(
        episode_length=episode_length,
        randomize_first_episode_length=True,
    )

    def run_episode(*, seed: int | None = None) -> int:
        env.reset(seed=seed)
        for length in range(1, episode_length + 1):
            _, _, _, truncated, _ = env.step(0)
            if truncated:
                return length
        raise AssertionError("episode did not truncate")

    # RLlib may reset once to apply a worker seed before sampling starts.
    env.reset(seed=17)
    first_length = run_episode()
    assert 1 <= first_length <= episode_length
    assert first_length != episode_length
    assert run_episode() == episode_length
    assert run_episode() == episode_length


def test_first_episode_length_randomization_is_seeded_and_rng_isolated(make_env):
    def trace(randomize: bool):
        env = make_env(
            episode_length=97,
            randomize_first_episode_length=randomize,
            diagnostics=FULL_DIAGNOSTICS,
        )
        _, info = env.reset(seed=23)
        output = []
        for step in range(97):
            action = step % 2
            _, reward, _, truncated, info = env.step(action)
            output.append(
                (
                    info["state_current"],
                    info["raw_token_current"],
                    info["visible_token_current"],
                    reward,
                )
            )
            if truncated:
                break
        return output

    randomized = trace(True)
    assert randomized == trace(True)
    assert randomized == trace(False)[: len(randomized)]


def test_first_episode_length_randomization_requires_bool(make_env):
    with pytest.raises(TypeError, match="randomize_first_episode_length"):
        make_env(randomize_first_episode_length=1)


def test_presentation_scrambling_does_not_change_latent_path(make_env):
    def run(mode: str):
        env = make_env(
            delay=0,
            observation={
                "token": {"offset": 0, "depth": 1},
                "action": None,
                "token_scrambling": mode,
            },
            diagnostics=FULL_DIAGNOSTICS,
        )
        _, info = env.reset(seed=31)
        latent, visible, raw_beliefs = [], [], []
        for step in range(200):
            latent.append(
                (
                    info["state_current"],
                    info["raw_token_current"],
                    info["visible_source_token"],
                )
            )
            visible.append(info["visible_token_current"])
            raw_beliefs.append(info["raw_belief_current"])
            _, _, _, _, info = env.step(step % 2)
        return latent, visible, raw_beliefs

    plain_latent, plain_visible, plain_raw_beliefs = run("none")
    scrambled_latent, scrambled_visible, scrambled_raw_beliefs = run("uniform")
    assert plain_latent == scrambled_latent
    np.testing.assert_allclose(plain_raw_beliefs, scrambled_raw_beliefs)
    assert plain_visible != scrambled_visible
    assert plain_visible == [source for _, _, source in plain_latent]


def test_diagnostics_are_opt_in(make_env):
    env = make_env()
    _, reset_info = env.reset(seed=41)
    assert reset_info == {"decision_step": 0}
    _, _, _, _, step_info = env.step(0)
    assert step_info == {"decision_step": 1}


def edge_model_factory(*, deterministic=False) -> HMMModel:
    edges = np.array([[[0.2, 0.3], [0.1, 0.1]], [[0.4, 0.1], [0.2, 0.6]]])
    if deterministic:
        edges = np.array([[[0, 1], [0, 0]], [[0, 0], [1, 0]]])
    return HMMModel(
        initial_distribution=np.array([1.0, 0.0] if deterministic else [0.75, 0.25]),
        transition_matrix=edges.sum(axis=0),
        emission_matrix=edges.sum(axis=2).T,
        edge_transition_matrices=edges,
    )


class InlineEdgeTask(InlineGuessTask):
    def resolve_action(self, action, state, model):
        control = np.eye(model.n_states) if action == 0 else np.eye(model.n_states)[::-1]
        edges = model.edge_transition_matrices @ control
        return ActionDecision(action, action, edges.sum(axis=0), edge_transition_matrices=edges)


def edge_env_config(**overrides):
    return {
        "model": {"factory": f"{__name__}:edge_model_factory"},
        "task": {"class": f"{__name__}:InlineEdgeTask"},
        "diagnostics": FULL_DIAGNOSTICS,
        **overrides,
    }


@pytest.mark.parametrize("change", ["shape", "negative", "nan", "transition", "emission"])
def test_edge_model_validates_probability_contract(change):
    model = edge_model_factory()
    edges = model.edge_transition_matrices.copy()
    transition = model.transition_matrix.copy()
    emission = model.emission_matrix.copy()
    if change == "shape":
        edges = edges[:1]
    elif change == "negative":
        edges[0, 0, 0] = -0.1
    elif change == "nan":
        edges[0, 0, 0] = np.nan
    elif change == "transition":
        transition = np.eye(2)
    else:
        emission = np.eye(2)
    with pytest.raises(ValueError, match="edge_transition_matrices"):
        HMMModel(model.initial_distribution, transition, emission, edge_transition_matrices=edges)


def test_edge_model_owns_immutable_copy_and_exact_filter():
    model = edge_model_factory()
    edges = model.edge_transition_matrices.copy()
    copied = HMMModel(
        model.initial_distribution, model.transition_matrix, model.emission_matrix,
        edge_transition_matrices=edges,
    )
    edges[:] = 0
    np.testing.assert_array_equal(copied.edge_transition_matrices, model.edge_transition_matrices)
    assert not copied.edge_transition_matrices.flags.writeable
    expected = model.initial_distribution @ model.edge_transition_matrices[0]
    np.testing.assert_allclose(
        condition_edge(model.initial_distribution, model.edge_transition_matrices, 0),
        expected / expected.sum(),
    )
    with pytest.raises(ValueError, match="zero probability"):
        condition_edge(model.initial_distribution, edges, 0)
    with pytest.raises(ValueError, match="observation"):
        condition_edge(model.initial_distribution, model.edge_transition_matrices, 2)
    with pytest.raises(ValueError, match="shape"):
        condition_edge(model.initial_distribution, np.zeros((2, 3, 3)), 0)


def test_edge_reset_executes_a_neutral_edge_before_first_decision():
    env = HMMEnv(edge_env_config(model={
        "factory": f"{__name__}:edge_model_factory", "kwargs": {"deterministic": True}
    }))
    observation, info = env.reset(seed=11)
    assert info["state_current"] == 1
    assert info["raw_token_current"] == 0
    assert info["decision_step"] == 0
    np.testing.assert_array_equal(info["belief_current"], [0, 1])
    np.testing.assert_array_equal(observation[-2:], [0, 0])
    _, _, _, _, info = env.step(0)
    assert info["state_before"] == 1
    assert info["state_after"] == 0
    assert info["raw_token_after"] == 1
    np.testing.assert_array_equal(info["belief_current"], [1, 0])


def test_edge_reset_and_action_conditioned_filter_with_scrambling():
    plain = HMMEnv(edge_env_config())
    scrambled = HMMEnv(edge_env_config(observation={"token_scrambling": "uniform"}))
    _, info = plain.reset(seed=59)
    _, scrambled_info = scrambled.reset(seed=59)
    model = plain.model
    belief = model.initial_distribution @ model.edge_transition_matrices[info["raw_token_current"]]
    belief /= belief.sum()
    scrambled_belief = model.initial_distribution @ model.transition_matrix
    np.testing.assert_allclose(info["belief_current"], belief)
    np.testing.assert_allclose(scrambled_info["belief_current"], scrambled_belief)
    for action in [0, 1, 1, 0] * 20:
        _, reward, _, _, info = plain.step(action)
        _, scrambled_reward, _, _, scrambled_info = scrambled.step(action)
        edges = info["executed_edge_transition_matrices"]
        belief = belief @ edges[info["raw_token_current"]]
        belief /= belief.sum()
        scrambled_belief = scrambled_belief @ edges.sum(axis=0)
        np.testing.assert_allclose(info["belief_current"], belief)
        np.testing.assert_allclose(info["raw_belief_current"], belief)
        np.testing.assert_allclose(scrambled_info["belief_current"], scrambled_belief)
        np.testing.assert_allclose(scrambled_info["raw_belief_current"], belief)
        assert info["state_current"] == scrambled_info["state_current"]
        assert info["raw_token_current"] == scrambled_info["raw_token_current"]
        assert reward == scrambled_reward


def test_edge_delay_one_delivers_previous_token_and_filters_exactly():
    env = HMMEnv(
        edge_env_config(
            delay=1,
            observation={"action": None},
            episode_length=32,
        )
    )
    observation, info = env.reset(seed=7)
    model = env.model
    np.testing.assert_array_equal(observation, np.zeros(model.n_tokens))
    assert info["visible_token_current"] is None
    assert info["visible_source_token"] is None
    expected = model.initial_distribution @ model.transition_matrix
    np.testing.assert_allclose(info["belief_current"], expected)
    np.testing.assert_allclose(info["raw_belief_current"], expected)

    source_belief = model.initial_distribution
    pending_edges = model.edge_transition_matrices
    for action in [0, 1, 1, 0]:
        token_before = info["raw_token_current"]
        observation, _, _, _, info = env.step(action)
        executed_edges = info["executed_edge_transition_matrices"]
        source_belief = condition_edge(
            source_belief,
            pending_edges,
            token_before,
        )
        expected = source_belief @ executed_edges.sum(axis=0)
        assert info["visible_token_current"] == token_before
        assert info["visible_source_token"] == token_before
        np.testing.assert_array_equal(
            observation,
            np.eye(model.n_tokens, dtype=np.float32)[token_before],
        )
        np.testing.assert_allclose(info["belief_current"], expected)
        np.testing.assert_allclose(info["raw_belief_current"], expected)
        pending_edges = executed_edges


def test_edge_delay_one_scrambling_preserves_latent_path_and_raw_belief():
    def trace(mode):
        env = HMMEnv(
            edge_env_config(
                delay=1,
                observation={
                    "action": None,
                    "token_scrambling": mode,
                },
                episode_length=64,
            )
        )
        _, info = env.reset(seed=19)
        output = []
        for action in [0, 1] * 16:
            observation, _, _, _, info = env.step(action)
            output.append(
                (
                    info["state_current"],
                    info["raw_token_current"],
                    info["visible_source_token"],
                    observation.copy(),
                    info["belief_current"].copy(),
                    info["raw_belief_current"].copy(),
                )
            )
        return output

    plain = trace("none")
    scrambled = trace("uniform")
    assert [
        (state, raw_token, visible_source)
        for state, raw_token, visible_source, _, _, _ in plain
    ] == [
        (state, raw_token, visible_source)
        for state, raw_token, visible_source, _, _, _ in scrambled
    ]
    np.testing.assert_allclose(
        [raw_belief for *_, raw_belief in plain],
        [raw_belief for *_, raw_belief in scrambled],
    )
    assert any(
        not np.array_equal(plain_observation, scrambled_observation)
        for (
            (_, _, _, plain_observation, _, _),
            (_, _, _, scrambled_observation, _, _),
        ) in zip(plain, scrambled)
    )
    assert any(
        not np.allclose(plain_belief, scrambled_belief)
        for (
            (_, _, _, _, plain_belief, _),
            (_, _, _, _, scrambled_belief, _),
        ) in zip(plain, scrambled)
    )


def test_edge_neutral_fallback_and_inconsistent_decisions():
    env = HMMEnv(edge_env_config(task={"class": f"{__name__}:InlineGuessTask"}))
    env.reset(seed=7)
    _, _, _, _, info = env.step(0)
    np.testing.assert_array_equal(info["executed_edge_transition_matrices"], env.model.edge_transition_matrices)
    env.task.resolve_action = lambda *args: ActionDecision(0, 0, np.eye(2))
    with pytest.raises(ValueError, match="sum to transition_matrix"):
        env.step(0)
    env.task.resolve_action = lambda *args: ActionDecision(
        0, 0, env.model.transition_matrix, edge_transition_matrices=np.zeros((2, 2, 2))
    )
    with pytest.raises(ValueError, match="sum to transition_matrix"):
        env.step(0)
    state_env = HMMEnv(edge_env_config(model={"factory": f"{__name__}:tiny_model_factory"}))
    state_env.reset(seed=7)
    state_env.task.resolve_action = env.task.resolve_action
    with pytest.raises(ValueError, match="edge-emitting model"):
        state_env.step(0)


def test_edge_factor_composition_and_token_aggregation():
    factor = edge_model_factory()
    joint = compose_hmm_factors([factor, factor])
    for first, second in np.ndindex(2, 2):
        np.testing.assert_allclose(
            joint.edge_transition_matrices[first * 2 + second],
            np.kron(factor.edge_transition_matrices[first], factor.edge_transition_matrices[second]),
        )
    mapping = [[0, 1], [1, 0]]
    merged = compose_hmm_factors([factor, factor], token_map=mapping)
    np.testing.assert_allclose(merged.edge_transition_matrices[0], joint.edge_transition_matrices[[0, 3]].sum(axis=0))
    np.testing.assert_allclose(merged.edge_transition_matrices[1], joint.edge_transition_matrices[[1, 2]].sum(axis=0))
    with pytest.raises(ValueError, match="cannot mix"):
        compose_hmm_factors([factor, tiny_model_factory()])
    with pytest.raises(ValueError, match="directed couplings"):
        compose_hmm_factors([factor, factor], couplings=[{
            "parent": 0, "child": 1, "transition_matrices": [np.eye(2), np.eye(2)]
        }])


def test_edge_simulation_matches_joint_token_destination_probabilities():
    env = HMMEnv(edge_env_config(
        diagnostics={"state": True, "tokens": True, "transitions": True},
        observation={"action": None}, episode_length=20000,
    ))
    env.reset(seed=63)
    counts = np.zeros((2, 2, 2, 2))
    visits = np.zeros((2, 2))
    for step in range(20000):
        action = step % 2
        _, _, _, _, info = env.step(action)
        source = info["state_before"]
        visits[action, source] += 1
        counts[action, info["raw_token_after"], source, info["state_after"]] += 1
    for action in range(2):
        expected = env.task.resolve_action(action, 0, env.model).edge_transition_matrices
        np.testing.assert_allclose(counts[action] / visits[action, :, None], expected, atol=0.02)


@pytest.mark.parametrize("lifecycle", [{"episode_length": 8}, {"episode_length": None, "reset_emission": False}])
def test_edge_hmm_rllib_env_runner_integration(lifecycle):
    pytest.importorskip("ray")
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

    config = (
        PPOConfig()
        .environment(HMMEnv, env_config=edge_env_config(**lifecycle))
        .env_runners(num_env_runners=0, rollout_fragment_length=16)
        .rl_module(model_config={"fcnet_hiddens": [8]})
    )
    runner = SingleAgentEnvRunner(config=config)
    try:
        episodes = runner.sample(num_timesteps=16)
        assert sum(len(episode) for episode in episodes) == 16
        if lifecycle["episode_length"] is None:
            first = episodes[0]
            assert not first.is_terminated and not first.is_truncated
            assert first.get_infos(-1)["transition_step"] == 15
            following = runner.sample(num_timesteps=16)[0]
            assert following.id_ == first.id_
            assert not following.is_terminated and not following.is_truncated
            assert following.get_infos(-1)["transition_step"] == 31
            np.testing.assert_allclose(
                following.get_infos(0)["belief_current"],
                first.get_infos(-1)["belief_current"],
            )
    finally:
        runner.stop()


@pytest.mark.parametrize("edge", [False, True])
def test_no_reset_emission_starts_at_prior_and_clears_history(edge):
    factory = "edge_model_factory" if edge else "tiny_model_factory"
    env = HMMEnv(edge_env_config(
        model={"factory": f"{__name__}:{factory}"},
        task={"class": f"{__name__}:InlineGuessTask"},
        reset_emission=False,
        episode_length=None,
    ))
    for _ in range(2):
        obs, info = env.reset(seed=91)
        np.testing.assert_array_equal(obs, np.zeros(4))
        for key in ("raw_token_current", "visible_token_current", "visible_source_token"):
            assert info[key] is None
        for key in ("belief_current", "raw_belief_current"):
            np.testing.assert_array_equal(info[key], env.model.initial_distribution)
        expected_state = int(np.random.default_rng(np.random.SeedSequence(91, spawn_key=(0,))).choice(
            env.model.n_states, p=env.model.initial_distribution
        ))
        assert info["state_current"] == expected_state
        belief = env.model.initial_distribution
        for step in range(1100):
            obs, _, terminated, truncated, info = env.step(step % 2)
            assert not terminated and not truncated
            assert info["raw_token_before"] is None if step == 0 else info["raw_token_before"] in (0, 1)
            token = info["raw_token_current"]
            if edge:
                belief = condition_edge(belief, env.model.edge_transition_matrices, token)
            else:
                belief = measure(belief @ env.model.transition_matrix, env.model.emission_matrix, token)
            np.testing.assert_allclose(info["belief_current"], belief)
            np.testing.assert_allclose(info["raw_belief_current"], belief)
            np.testing.assert_array_equal(obs, np.r_[np.eye(2)[token], np.eye(2)[step % 2]])


def test_no_reset_emission_does_not_execute_neutral_edge():
    env = HMMEnv(edge_env_config(
        model={"factory": f"{__name__}:edge_model_factory", "kwargs": {"deterministic": True}},
        reset_emission=False,
    ))
    _, info = env.reset(seed=1)
    assert info["state_current"] == 0
    np.testing.assert_array_equal(info["belief_current"], [1, 0])
    _, _, _, _, info = env.step(0)
    assert info["state_before"] == 0 and info["state_after"] == 1
    assert info["raw_token_before"] is None and info["raw_token_after"] == 0


@pytest.mark.parametrize("overrides,error,match", [
    ({"reset_emission": False, "delay": 1}, ValueError, "reset_emission.*delay"),
    ({"reset_emission": 0}, TypeError, "reset_emission"),
    ({"episode_length": None, "randomize_first_episode_length": True}, ValueError, "randomize_first_episode_length"),
])
def test_lifecycle_configuration_rejects_unsupported_combinations(overrides, error, match):
    with pytest.raises(error, match=match):
        HMMEnv(edge_env_config(**overrides))
