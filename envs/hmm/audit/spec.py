"""Validated specification and loaders for deterministic HMM/POMDP audits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from envs.hmm.model import HMMModel, stationary_distribution


def _as_prob_array(value: Any, *, name: str, ndim: int) -> np.ndarray:
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {arr.ndim}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    if (arr < 0.0).any():
        raise ValueError(f"{name} must be non-negative")
    return arr


def _resolve_symbol(import_path: str) -> Any:
    if ":" not in import_path:
        raise ValueError(
            "import path must use 'package.module:symbol' format, "
            f"got {import_path!r}"
        )
    module_name, attr_path = import_path.split(":", 1)
    obj: Any = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass(frozen=True, slots=True)
class AuditSpec:
    """Domain-independent finite HMM / POMDP specification for CPU auditing.

    Supports both passive (uncontrolled) and controlled dynamics, both
    state-emitting and edge-emitting observation models, ``delay`` in {0, 1},
    ``reset_emission`` in {True, False}, and arbitrary tabular reward matrices.
    """

    initial_distribution: np.ndarray
    transition_matrices: np.ndarray
    emission_matrices: np.ndarray
    reward_matrix: np.ndarray
    edge_matrices: np.ndarray | None = None
    episode_length: int = 1024
    delay: int = 0
    reset_emission: bool = True
    reset_edge_matrices: np.ndarray | None = None
    state_labels: tuple[str, ...] | None = None
    token_labels: tuple[str, ...] | None = None
    action_labels: tuple[str, ...] | None = None
    aggregation_matrix: np.ndarray | None = None
    name: str = "hmm"

    def __post_init__(self) -> None:
        initial = _as_prob_array(
            self.initial_distribution, name="initial_distribution", ndim=1
        )
        transitions = _as_prob_array(
            self.transition_matrices, name="transition_matrices", ndim=3
        )
        emissions = _as_prob_array(
            self.emission_matrices, name="emission_matrices", ndim=3
        )
        reward = np.array(self.reward_matrix, dtype=np.float64, copy=True)
        if reward.ndim != 2 or not np.isfinite(reward).all():
            raise ValueError("reward_matrix must be a finite 2D array of shape (S, A)")

        n_states = int(initial.shape[0])
        if n_states == 0:
            raise ValueError("initial_distribution must be non-empty")
        if not np.isclose(initial.sum(), 1.0, atol=1e-12):
            raise ValueError("initial_distribution must sum to one")

        n_actions = int(transitions.shape[0])
        if n_actions == 0:
            raise ValueError("transition_matrices must contain at least one action")
        if transitions.shape != (n_actions, n_states, n_states):
            raise ValueError(
                "transition_matrices must have shape "
                f"({n_actions}, {n_states}, {n_states}), got {transitions.shape}"
            )
        if not np.allclose(transitions.sum(axis=2), 1.0, atol=1e-12):
            raise ValueError("each row of transition_matrices must sum to one")

        if emissions.shape[:2] != (n_actions, n_states) or emissions.shape[2] == 0:
            raise ValueError(
                "emission_matrices must have shape (n_actions, n_states, n_tokens) "
                f"with n_tokens >= 1, got {emissions.shape}"
            )
        if not np.allclose(emissions.sum(axis=2), 1.0, atol=1e-12):
            raise ValueError("each row of emission_matrices must sum to one")
        n_tokens = int(emissions.shape[2])

        if reward.shape != (n_states, n_actions):
            raise ValueError(
                f"reward_matrix must have shape ({n_states}, {n_actions}), "
                f"got {reward.shape}"
            )

        edges: np.ndarray | None = None
        reset_edges: np.ndarray | None = None
        if self.edge_matrices is not None:
            edges = _as_prob_array(self.edge_matrices, name="edge_matrices", ndim=4)
            expected_edge_shape = (n_actions, n_tokens, n_states, n_states)
            if edges.shape != expected_edge_shape:
                raise ValueError(
                    f"edge_matrices must have shape {expected_edge_shape}, "
                    f"got {edges.shape}"
                )
            if not np.allclose(edges.sum(axis=1), transitions, atol=1e-12, rtol=0.0):
                raise ValueError(
                    "edge_matrices summed over tokens must equal transition_matrices"
                )
            derived_emissions = edges.sum(axis=3).transpose(0, 2, 1)
            if not np.allclose(derived_emissions, emissions, atol=1e-12, rtol=0.0):
                raise ValueError(
                    "edge_matrices summed over destinations must equal emission_matrices"
                )
            if self.reset_edge_matrices is not None:
                reset_edges = _as_prob_array(
                    self.reset_edge_matrices, name="reset_edge_matrices", ndim=3
                )
                if reset_edges.shape != (n_tokens, n_states, n_states):
                    raise ValueError(
                        "reset_edge_matrices must have shape "
                        f"({n_tokens}, {n_states}, {n_states})"
                    )
                if not np.allclose(reset_edges.sum(axis=(0, 2)), 1.0, atol=1e-12):
                    raise ValueError("reset_edge_matrices must be row-stochastic")
            else:
                reset_edges = edges[0].copy()
            edges.setflags(write=False)
            reset_edges.setflags(write=False)

        if isinstance(self.episode_length, (bool, np.bool_)) or int(self.episode_length) <= 0:
            raise ValueError("episode_length must be a positive integer")
        if self.delay not in (0, 1):
            raise ValueError("delay must be 0 or 1")
        if not isinstance(self.reset_emission, bool):
            raise TypeError("reset_emission must be a bool")
        if not self.reset_emission and self.delay != 0:
            raise ValueError("reset_emission=False requires delay=0")
        if edges is not None and self.delay == 1 and n_actions > 1:
            if not np.allclose(edges, edges[0:1], atol=1e-12, rtol=0.0):
                raise ValueError(
                    "controlled edge-emitting specs currently require delay=0"
                )

        agg: np.ndarray | None = None
        if self.aggregation_matrix is not None:
            agg = np.array(self.aggregation_matrix, dtype=np.float64, copy=True)
            if agg.ndim != 2 or agg.shape[0] != n_states or agg.shape[1] == 0:
                raise ValueError(
                    "aggregation_matrix must have shape (n_states, n_coarse) "
                    "with n_coarse >= 1"
                )
            if not np.isfinite(agg).all() or (agg < 0.0).any():
                raise ValueError("aggregation_matrix must be finite and non-negative")
            if not np.allclose(agg.sum(axis=1), 1.0, atol=1e-12):
                raise ValueError("each row of aggregation_matrix must sum to one")
            agg.setflags(write=False)

        if self.state_labels is not None and len(self.state_labels) != n_states:
            raise ValueError("state_labels must match n_states")
        if self.token_labels is not None and len(self.token_labels) != n_tokens:
            raise ValueError("token_labels must match n_tokens")
        if self.action_labels is not None and len(self.action_labels) != n_actions:
            raise ValueError("action_labels must match n_actions")

        initial.setflags(write=False)
        transitions.setflags(write=False)
        emissions.setflags(write=False)
        reward.setflags(write=False)

        object.__setattr__(self, "initial_distribution", initial)
        object.__setattr__(self, "transition_matrices", transitions)
        object.__setattr__(self, "emission_matrices", emissions)
        object.__setattr__(self, "reward_matrix", reward)
        object.__setattr__(self, "edge_matrices", edges)
        object.__setattr__(self, "reset_edge_matrices", reset_edges)
        object.__setattr__(self, "episode_length", int(self.episode_length))
        object.__setattr__(self, "aggregation_matrix", agg)

    @property
    def n_states(self) -> int:
        return int(self.initial_distribution.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.emission_matrices.shape[2])

    @property
    def n_actions(self) -> int:
        return int(self.transition_matrices.shape[0])

    @property
    def is_edge_emitting(self) -> bool:
        return self.edge_matrices is not None

    @property
    def is_controlled(self) -> bool:
        if self.n_actions <= 1:
            return False
        t0 = self.transition_matrices[0]
        if not np.allclose(self.transition_matrices, t0[None, :, :], atol=1e-12, rtol=0.0):
            return True
        e0 = self.emission_matrices[0]
        if not np.allclose(self.emission_matrices, e0[None, :, :], atol=1e-12, rtol=0.0):
            return True
        if self.edge_matrices is not None:
            k0 = self.edge_matrices[0]
            if not np.allclose(self.edge_matrices, k0[None, :, :, :], atol=1e-12, rtol=0.0):
                return True
        return False

    def step_kernels(self) -> np.ndarray:
        """Return joint step belief-update kernels of shape (A, O, S, S).

        ``K[a, o, s, s']`` is the joint probability of observing ``o`` and
        arriving at state ``s'`` when starting in decision-time state ``s`` and
        executing action ``a``, matching ``HMMEnv`` timing for ``delay`` 0/1.
        """
        if self.edge_matrices is not None:
            return self.edge_matrices
        if self.delay == 0:
            # Transition s -> s' via T_a, then emit o from s' via E_a[s', o].
            return np.einsum("aij,ajo->aoij", self.transition_matrices, self.emission_matrices)
        # delay == 1: emit o from current state s via E_a[s, o], then transition s -> s' via T_a.
        return np.einsum("aio,aij->aoij", self.emission_matrices, self.transition_matrices)

    def initial_decision_distribution(self) -> np.ndarray:
        """Marginal latent-state distribution at decision step t=0."""
        if self.is_edge_emitting and self.reset_emission and self.delay == 0:
            assert self.reset_edge_matrices is not None
            return self.initial_distribution @ self.reset_edge_matrices.sum(axis=0)
        return self.initial_distribution.copy()

    @classmethod
    def from_hmm_model(
        cls,
        model: HMMModel,
        *,
        reward_mode: str = "next_token",
        reward_matrix: np.ndarray | None = None,
        episode_length: int = 1024,
        delay: int = 0,
        reset_emission: bool = True,
        action_labels: Sequence[str] | None = None,
        aggregation_matrix: np.ndarray | None = None,
        name: str = "hmm",
    ) -> AuditSpec:
        """Build a passive (uncontrolled) AuditSpec from an ``HMMModel``."""
        if reward_matrix is not None:
            reward = np.asarray(reward_matrix, dtype=np.float64)
            if reward.ndim != 2 or reward.shape[0] != model.n_states:
                raise ValueError(
                    "reward_matrix must have shape (model.n_states, n_actions)"
                )
            n_actions = int(reward.shape[1])
            labels = (
                tuple(str(a) for a in action_labels)
                if action_labels is not None
                else None
            )
        elif reward_mode == "next_token":
            n_actions = model.n_tokens
            if model.edge_transition_matrices is not None:
                reward = model.emission_matrix.copy()
            elif delay == 0:
                reward = model.transition_matrix @ model.emission_matrix
            else:
                reward = model.emission_matrix.copy()
            labels = (
                tuple(str(a) for a in action_labels)
                if action_labels is not None
                else model.token_labels
            )
        elif reward_mode == "state_guess":
            n_actions = model.n_states
            reward = np.eye(model.n_states, dtype=np.float64)
            labels = (
                tuple(str(a) for a in action_labels)
                if action_labels is not None
                else model.state_labels
            )
        else:
            raise ValueError(
                f"unknown reward_mode {reward_mode!r}; expected 'next_token', "
                "'state_guess', or an explicit reward_matrix"
            )

        transitions = np.broadcast_to(
            model.transition_matrix[None, :, :],
            (n_actions, model.n_states, model.n_states),
        ).copy()
        emissions = np.broadcast_to(
            model.emission_matrix[None, :, :],
            (n_actions, model.n_states, model.n_tokens),
        ).copy()
        edges = None
        if model.edge_transition_matrices is not None:
            edges = np.broadcast_to(
                model.edge_transition_matrices[None, :, :, :],
                (n_actions, model.n_tokens, model.n_states, model.n_states),
            ).copy()

        return cls(
            initial_distribution=model.initial_distribution,
            transition_matrices=transitions,
            emission_matrices=emissions,
            reward_matrix=reward,
            edge_matrices=edges,
            episode_length=episode_length,
            delay=delay,
            reset_emission=reset_emission,
            state_labels=model.state_labels,
            token_labels=model.token_labels,
            action_labels=labels,
            aggregation_matrix=aggregation_matrix,
            name=name,
        )

    @classmethod
    def from_controlled_edges(
        cls,
        edge_matrices: np.ndarray,
        *,
        initial_distribution: np.ndarray | None = None,
        reward_matrix: np.ndarray | None = None,
        reward_on_dest_state: Sequence[float] | np.ndarray | None = None,
        reward_on_transition_token: np.ndarray | None = None,
        episode_length: int = 1024,
        delay: int = 0,
        reset_emission: bool = False,
        reset_edge_matrices: np.ndarray | None = None,
        state_labels: Sequence[str] | None = None,
        token_labels: Sequence[str] | None = None,
        action_labels: Sequence[str] | None = None,
        aggregation_matrix: np.ndarray | None = None,
        name: str = "controlled_edge_hmm",
    ) -> AuditSpec:
        """Build a controlled edge-emitting AuditSpec from kernels (A, O, S, S)."""
        edges = _as_prob_array(edge_matrices, name="edge_matrices", ndim=4)
        n_actions, n_tokens, n_states, n_states_dst = edges.shape
        if n_states != n_states_dst:
            raise ValueError("edge_matrices state dimensions must be square")
        transitions = edges.sum(axis=1)
        emissions = edges.sum(axis=3).transpose(0, 2, 1)

        if initial_distribution is None:
            initial = stationary_distribution(transitions.mean(axis=0))
        else:
            initial = np.asarray(initial_distribution, dtype=np.float64)

        reward = _resolve_controlled_reward(
            n_states=n_states,
            n_actions=n_actions,
            transitions=transitions,
            kernels=edges,
            reward_matrix=reward_matrix,
            reward_on_dest_state=reward_on_dest_state,
            reward_on_transition_token=reward_on_transition_token,
        )
        return cls(
            initial_distribution=initial,
            transition_matrices=transitions,
            emission_matrices=emissions,
            reward_matrix=reward,
            edge_matrices=edges,
            episode_length=episode_length,
            delay=delay,
            reset_emission=reset_emission,
            reset_edge_matrices=reset_edge_matrices,
            state_labels=None if state_labels is None else tuple(map(str, state_labels)),
            token_labels=None if token_labels is None else tuple(map(str, token_labels)),
            action_labels=None if action_labels is None else tuple(map(str, action_labels)),
            aggregation_matrix=aggregation_matrix,
            name=name,
        )

    @classmethod
    def from_controlled_transitions(
        cls,
        transition_matrices: np.ndarray,
        emission_matrix: np.ndarray,
        *,
        initial_distribution: np.ndarray | None = None,
        reward_matrix: np.ndarray | None = None,
        reward_on_dest_state: Sequence[float] | np.ndarray | None = None,
        reward_on_transition_token: np.ndarray | None = None,
        episode_length: int = 1024,
        delay: int = 0,
        reset_emission: bool = True,
        state_labels: Sequence[str] | None = None,
        token_labels: Sequence[str] | None = None,
        action_labels: Sequence[str] | None = None,
        aggregation_matrix: np.ndarray | None = None,
        name: str = "controlled_hmm",
    ) -> AuditSpec:
        """Build a controlled state-emitting AuditSpec from T (A, S, S) and E (S, O) or (A, S, O)."""
        transitions = _as_prob_array(
            transition_matrices, name="transition_matrices", ndim=3
        )
        n_actions, n_states, n_states_dst = transitions.shape
        if n_states != n_states_dst:
            raise ValueError("transition_matrices must be square on the last two axes")

        emiss_arr = np.asarray(emission_matrix, dtype=np.float64)
        if emiss_arr.ndim == 2:
            emissions = np.broadcast_to(
                emiss_arr[None, :, :], (n_actions, n_states, emiss_arr.shape[1])
            ).copy()
        elif emiss_arr.ndim == 3:
            emissions = emiss_arr.copy()
        else:
            raise ValueError("emission_matrix must have 2 or 3 dimensions")

        if initial_distribution is None:
            initial = stationary_distribution(transitions.mean(axis=0))
        else:
            initial = np.asarray(initial_distribution, dtype=np.float64)

        kernels = np.einsum("aij,ajo->aoij", transitions, emissions)
        reward = _resolve_controlled_reward(
            n_states=n_states,
            n_actions=n_actions,
            transitions=transitions,
            kernels=kernels,
            reward_matrix=reward_matrix,
            reward_on_dest_state=reward_on_dest_state,
            reward_on_transition_token=reward_on_transition_token,
        )
        return cls(
            initial_distribution=initial,
            transition_matrices=transitions,
            emission_matrices=emissions,
            reward_matrix=reward,
            edge_matrices=None,
            episode_length=episode_length,
            delay=delay,
            reset_emission=reset_emission,
            state_labels=None if state_labels is None else tuple(map(str, state_labels)),
            token_labels=None if token_labels is None else tuple(map(str, token_labels)),
            action_labels=None if action_labels is None else tuple(map(str, action_labels)),
            aggregation_matrix=aggregation_matrix,
            name=name,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditSpec:
        """Construct an AuditSpec from a JSON-serializable dictionary."""
        cfg = dict(data)
        if "model_factory" in cfg:
            factory = _resolve_symbol(str(cfg.pop("model_factory")))
            model_kwargs = dict(cfg.pop("model_kwargs", {}))
            model = factory(**model_kwargs)
            if isinstance(model, AuditSpec):
                return model
            if not isinstance(model, HMMModel):
                raise TypeError("model_factory must return HMMModel or AuditSpec")
            return cls.from_hmm_model(
                model,
                reward_mode=str(cfg.pop("reward_mode", "next_token")),
                reward_matrix=cfg.pop("reward_matrix", None),
                episode_length=int(cfg.pop("episode_length", 1024)),
                delay=int(cfg.pop("delay", 0)),
                reset_emission=bool(cfg.pop("reset_emission", True)),
                action_labels=cfg.pop("action_labels", None),
                aggregation_matrix=cfg.pop("aggregation_matrix", None),
                name=str(cfg.pop("name", "hmm")),
            )
        if "edge_matrices" in cfg and cfg["edge_matrices"] is not None:
            edges = np.asarray(cfg.pop("edge_matrices"), dtype=np.float64)
            if edges.ndim == 3:
                # Passive edge-emitting HMM
                transitions = edges.sum(axis=0)
                emissions = edges.sum(axis=2).T
                initial = cfg.pop("initial_distribution", None)
                if initial is None:
                    initial = stationary_distribution(transitions)
                model = HMMModel(
                    initial_distribution=np.asarray(initial, dtype=np.float64),
                    transition_matrix=transitions,
                    emission_matrix=emissions,
                    edge_transition_matrices=edges,
                    state_labels=None
                    if cfg.get("state_labels") is None
                    else tuple(map(str, cfg.pop("state_labels"))),
                    token_labels=None
                    if cfg.get("token_labels") is None
                    else tuple(map(str, cfg.pop("token_labels"))),
                )
                return cls.from_hmm_model(
                    model,
                    reward_mode=str(cfg.pop("reward_mode", "next_token")),
                    reward_matrix=cfg.pop("reward_matrix", None),
                    episode_length=int(cfg.pop("episode_length", 1024)),
                    delay=int(cfg.pop("delay", 0)),
                    reset_emission=bool(cfg.pop("reset_emission", True)),
                    action_labels=cfg.pop("action_labels", None),
                    aggregation_matrix=cfg.pop("aggregation_matrix", None),
                    name=str(cfg.pop("name", "hmm")),
                )
            return cls.from_controlled_edges(
                edges,
                initial_distribution=cfg.pop("initial_distribution", None),
                reward_matrix=cfg.pop("reward_matrix", None),
                reward_on_dest_state=cfg.pop("reward_on_dest_state", None),
                reward_on_transition_token=cfg.pop("reward_on_transition_token", None),
                episode_length=int(cfg.pop("episode_length", 1024)),
                delay=int(cfg.pop("delay", 0)),
                reset_emission=bool(cfg.pop("reset_emission", False)),
                reset_edge_matrices=cfg.pop("reset_edge_matrices", None),
                state_labels=cfg.pop("state_labels", None),
                token_labels=cfg.pop("token_labels", None),
                action_labels=cfg.pop("action_labels", None),
                aggregation_matrix=cfg.pop("aggregation_matrix", None),
                name=str(cfg.pop("name", "controlled_edge_hmm")),
            )

        if "transition_matrices" in cfg:
            return cls.from_controlled_transitions(
                np.asarray(cfg.pop("transition_matrices"), dtype=np.float64),
                np.asarray(cfg.pop("emission_matrix"), dtype=np.float64),
                initial_distribution=cfg.pop("initial_distribution", None),
                reward_matrix=cfg.pop("reward_matrix", None),
                reward_on_dest_state=cfg.pop("reward_on_dest_state", None),
                reward_on_transition_token=cfg.pop("reward_on_transition_token", None),
                episode_length=int(cfg.pop("episode_length", 1024)),
                delay=int(cfg.pop("delay", 0)),
                reset_emission=bool(cfg.pop("reset_emission", True)),
                state_labels=cfg.pop("state_labels", None),
                token_labels=cfg.pop("token_labels", None),
                action_labels=cfg.pop("action_labels", None),
                aggregation_matrix=cfg.pop("aggregation_matrix", None),
                name=str(cfg.pop("name", "controlled_hmm")),
            )

        if "transition_matrix" in cfg and "emission_matrix" in cfg:
            transition = np.asarray(cfg.pop("transition_matrix"), dtype=np.float64)
            emission = np.asarray(cfg.pop("emission_matrix"), dtype=np.float64)
            initial = cfg.pop("initial_distribution", None)
            if initial is None:
                initial = stationary_distribution(transition)
            model = HMMModel(
                initial_distribution=np.asarray(initial, dtype=np.float64),
                transition_matrix=transition,
                emission_matrix=emission,
                state_labels=None
                if cfg.get("state_labels") is None
                else tuple(map(str, cfg.pop("state_labels"))),
                token_labels=None
                if cfg.get("token_labels") is None
                else tuple(map(str, cfg.pop("token_labels"))),
            )
            return cls.from_hmm_model(
                model,
                reward_mode=str(cfg.pop("reward_mode", "next_token")),
                reward_matrix=cfg.pop("reward_matrix", None),
                episode_length=int(cfg.pop("episode_length", 1024)),
                delay=int(cfg.pop("delay", 0)),
                reset_emission=bool(cfg.pop("reset_emission", True)),
                action_labels=cfg.pop("action_labels", None),
                aggregation_matrix=cfg.pop("aggregation_matrix", None),
                name=str(cfg.pop("name", "hmm")),
            )

        raise ValueError(
            "spec dictionary must specify one of 'model_factory', 'edge_matrices', "
            "'transition_matrices', or ('transition_matrix' and 'emission_matrix')"
        )


def _resolve_controlled_reward(
    *,
    n_states: int,
    n_actions: int,
    transitions: np.ndarray,
    kernels: np.ndarray,
    reward_matrix: np.ndarray | None,
    reward_on_dest_state: Sequence[float] | np.ndarray | None,
    reward_on_transition_token: np.ndarray | None,
) -> np.ndarray:
    provided = sum(
        x is not None
        for x in (reward_matrix, reward_on_dest_state, reward_on_transition_token)
    )
    if provided != 1:
        raise ValueError(
            "controlled spec requires exactly one of 'reward_matrix', "
            "'reward_on_dest_state', or 'reward_on_transition_token'"
        )
    if reward_matrix is not None:
        return np.asarray(reward_matrix, dtype=np.float64)
    if reward_on_dest_state is not None:
        dest = np.asarray(reward_on_dest_state, dtype=np.float64)
        if dest.shape != (n_states,):
            raise ValueError(
                f"reward_on_dest_state must have shape ({n_states},), got {dest.shape}"
            )
        # R[s, a] = sum_{s'} T[a, s, s'] * dest[s']
        return np.einsum("aij,j->ia", transitions, dest)
    assert reward_on_transition_token is not None
    r_full = np.asarray(reward_on_transition_token, dtype=np.float64)
    if r_full.shape != kernels.shape:
        raise ValueError(
            f"reward_on_transition_token must have shape {kernels.shape}, "
            f"got {r_full.shape}"
        )
    return np.einsum("aoij,aoij->ia", kernels, r_full)


def load_spec(
    source: str | Path,
    *,
    kwargs: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AuditSpec:
    """Load an AuditSpec from a JSON file path or 'pkg.mod:factory' import path."""
    call_kwargs = dict(kwargs or {})
    override_map = dict(overrides or {})
    source_str = str(source)
    path = Path(source_str)
    if path.exists() and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError("JSON spec file must contain a JSON object")
        merged = dict(data)
        merged.update(override_map)
        return AuditSpec.from_dict(merged)

    symbol = _resolve_symbol(source_str)
    result = symbol(**call_kwargs) if callable(symbol) else symbol
    if isinstance(result, AuditSpec):
        if not override_map:
            return result
        return _apply_spec_overrides(result, override_map)
    if isinstance(result, HMMModel):
        return AuditSpec.from_hmm_model(
            result,
            reward_mode=str(override_map.get("reward_mode", "next_token")),
            reward_matrix=override_map.get("reward_matrix"),
            episode_length=int(override_map.get("episode_length", 1024)),
            delay=int(override_map.get("delay", 0)),
            reset_emission=bool(override_map.get("reset_emission", True)),
            aggregation_matrix=override_map.get("aggregation_matrix"),
            name=str(override_map.get("name", source_str)),
        )
    if isinstance(result, Mapping):
        merged = dict(result)
        merged.update(override_map)
        return AuditSpec.from_dict(merged)
    raise TypeError(
        f"spec loader {source_str!r} returned unsupported type {type(result).__name__}"
    )


def _apply_spec_overrides(spec: AuditSpec, overrides: Mapping[str, Any]) -> AuditSpec:
    return AuditSpec(
        initial_distribution=spec.initial_distribution,
        transition_matrices=spec.transition_matrices,
        emission_matrices=spec.emission_matrices,
        reward_matrix=spec.reward_matrix,
        edge_matrices=spec.edge_matrices,
        episode_length=int(overrides.get("episode_length", spec.episode_length)),
        delay=int(overrides.get("delay", spec.delay)),
        reset_emission=bool(overrides.get("reset_emission", spec.reset_emission)),
        reset_edge_matrices=spec.reset_edge_matrices,
        state_labels=spec.state_labels,
        token_labels=spec.token_labels,
        action_labels=spec.action_labels,
        aggregation_matrix=overrides.get("aggregation_matrix", spec.aggregation_matrix),
        name=str(overrides.get("name", spec.name)),
    )
