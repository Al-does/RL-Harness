"""CPU fixtures for the generic JAX host loop and its snapshot formats."""

import json
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pytest

from harness import RunContext
from harness.artifacts import RunArtifacts

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from harness.jax_checkpoints import load_model_snapshot, read_checkpoint_metadata  # noqa: E402
from harness.jax_runner import run_jax  # noqa: E402


def _context(root, **kwargs):
    return RunContext(root, root / "results", root / "artifacts", smoke=True, **kwargs)


def _rows(context):
    path = RunArtifacts.from_context(context).metrics_path
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        del row["recorded_at"]
    return rows


@pytest.mark.parametrize("impl", ["threefry2x32", "unsafe_rbg"])
def test_runner_uses_all_seed_words(tmp_path, impl):
    def key_data(seed):
        run = run_jax(
            _context(tmp_path / str(seed), seed=seed),
            init=lambda key: key,
            update=lambda key: (key, {}),
            env_steps_per_update=1,
            target_env_steps=0,
        )
        return jax.random.key_data(run.state)

    with jax.default_prng_impl(impl), jax.enable_x64(False):
        base = key_data(42)
        np.testing.assert_array_equal(base, jax.random.key_data(jax.random.key(42)))
        assert not np.array_equal(base, key_data(42 + 2**32))
        assert not np.array_equal(base, key_data(42 + 2**32 + 2**64))
        assert not np.array_equal(base, key_data(2**64 - 1))


def test_interrupted_resume_restores_optimizer_keys_and_curves(tmp_path):
    optax = pytest.importorskip("optax")
    optimizer = optax.adam(0.01)

    class State(NamedTuple):
        params: jax.Array
        optimizer: optax.OptState
        key: jax.Array
        memory: jax.Array

    def init(key):
        params = jnp.zeros(3)
        return State(params, optimizer.init(params), key, jnp.zeros(3))

    def update(state):
        key, sample = jax.random.split(state.key)
        memory = state.memory + jax.random.normal(sample, (3,))
        delta, moments = optimizer.update(memory, state.optimizer, state.params)
        params = optax.apply_updates(state.params, delta)
        return State(params, moments, key, memory), {"stats/mean": params.mean()}

    def interrupted_projection(state):
        if int(state.optimizer[0].count) == 6:
            raise InterruptedError
        return state.params

    kwargs = dict(
        init=init,
        update=update,
        env_steps_per_update=10,
        target_env_steps=101,
        chunk_size=4,
        metadata={"widths": (3,)},
    )
    reference = _context(tmp_path / "reference")
    full = run_jax(reference, **kwargs)
    interrupted = _context(tmp_path / "interrupted")
    with pytest.raises(InterruptedError):
        run_jax(
            interrupted,
            **kwargs,
            checkpoint_steps=(30, 60),
            model_snapshot=interrupted_projection,
        )

    saved = sorted(RunArtifacts.from_context(interrupted).checkpoints_dir.iterdir())
    assert [read_checkpoint_metadata(p)["env_steps"] for p in saved] == [0, 30]
    resumed = _context(tmp_path / "resumed", resume_from=saved[-1])
    result = run_jax(resumed, **kwargs, checkpoint_steps=(30, 60))
    assert result.checkpoints[0] == saved[-1]
    assert result.env_steps == full.env_steps == 110
    assert result.updates == full.updates == 11
    assert _rows(resumed) == _rows(reference)[3:]
    assert jax.tree.structure(result.state) == jax.tree.structure(full.state)
    for actual, expected in zip(
        jax.tree.leaves(result.state), jax.tree.leaves(full.state), strict=True
    ):
        if jnp.issubdtype(expected.dtype, jax.dtypes.prng_key):
            actual, expected = (
                jax.random.key_data(actual),
                jax.random.key_data(expected),
            )
        np.testing.assert_array_equal(actual, expected)


def test_large_host_counts_coalesced_saves_and_model_only_analysis(tmp_path):
    context = _context(tmp_path)
    batch = 2_000_000_003
    result = run_jax(
        context,
        init=lambda key: (jnp.zeros(2, jnp.bfloat16), key),
        update=lambda state: ((state[0] + 1, state[1]), {"value": state[0][0]}),
        env_steps_per_update=batch,
        target_env_steps=3 * batch - 1,
        checkpoint_steps=(1, 0, 2, batch, 2, 3 * batch - 1, 3 * batch, 4 * batch),
        model_snapshot=lambda state: state[0],
    )
    assert result.env_steps == 3 * batch
    assert _rows(context) == [
        {"updates": i, "env_steps": i * batch, "value": i - 1} for i in (1, 2, 3)
    ]
    infos = [read_checkpoint_metadata(path) for path in result.checkpoints]
    assert [info["env_steps"] for info in infos] == [0, batch, 3 * batch]
    assert [info["thresholds"] for info in infos] == [
        [0],
        [1, 2, batch],
        [3 * batch - 1, 3 * batch],
    ]
    for path, info in zip(result.checkpoints, infos, strict=True):
        (path / "state.bin").unlink()
        model = load_model_snapshot(path, result.state[0])
        assert model.dtype == jnp.bfloat16
        np.testing.assert_array_equal(
            model, jnp.full((2,), info["updates"], jnp.bfloat16)
        )


def test_incompatible_or_damaged_checkpoint_fails_before_update(tmp_path):
    def unexpected_update(state):
        pytest.fail("unexpected update")

    kwargs = dict(
        init=lambda key: jnp.ones(2), update=unexpected_update, env_steps_per_update=4
    )
    result = run_jax(_context(tmp_path), **kwargs, target_env_steps=0)
    (path,) = result.checkpoints
    context = _context(tmp_path / "resume", resume_from=path)
    kwargs["target_env_steps"] = 5
    with pytest.raises(ValueError, match="same seed"):
        run_jax(replace(context, seed=1), **kwargs)
    with pytest.raises(ValueError, match="metadata"):
        run_jax(context, **kwargs, metadata={"new": True})
    with pytest.raises(ValueError, match="Incompatible pytree"):
        run_jax(context, **{**kwargs, "init": lambda key: jnp.ones(3)})
    with pytest.raises(ValueError, match="No model snapshot"):
        load_model_snapshot(path, result.state)
    (path / "state.bin").write_bytes(bytes(8))
    with pytest.raises(ValueError, match="Checksum"):
        run_jax(context, **kwargs)


@pytest.mark.parametrize("metrics", [{"updates": 1}, {"array": np.zeros(3)}])
def test_invalid_metrics_rejected_before_first_checkpoint(tmp_path, metrics):
    context = _context(tmp_path)
    with pytest.raises(ValueError, match="metric"):
        run_jax(
            context,
            init=lambda key: key,
            update=lambda state: (state, metrics),
            env_steps_per_update=1,
            target_env_steps=1,
        )
    assert not RunArtifacts.from_context(context).checkpoints_dir.exists()
