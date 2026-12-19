"""Cached inference and window training must evaluate the same policy."""

import jax
import jax.numpy as jnp
import numpy as np

from learners.jax import transformer as model


def test_cached_embeddings_match_causal_replay_across_reset_and_weight_change():
    spec = model.TransformerActorCritic(3, 2, d_model=16, n_layers=2, n_heads=2, context_len=3)
    first, second, data = jax.random.split(jax.random.key(42), 3)
    old = model.init_params(spec, first)
    new = model.init_params(spec, second)
    obs = jax.random.normal(data, (17, spec.obs_dim))
    episodes = (jnp.arange(len(obs)) >= 4).astype(jnp.int32)
    start = model.empty_cache(spec)

    def advance(cache, inputs):
        row, reset = inputs
        cache = jax.lax.cond(reset, lambda: start, lambda: cache)
        embedding, cache = model.encode_step(spec, old, cache, row)
        return cache, embedding

    _, actual = jax.lax.scan(advance, start, (obs, jnp.arange(len(obs)) == 4))
    expected = model.encode_window(spec, old, obs, episodes)
    np.testing.assert_allclose(actual, expected, atol=2e-6)

    # Refresh once with a short padded history and once after eviction.
    expected = model.encode_window(spec, new, obs, episodes)
    for index in (6, 16):
        previous = obs[max(4, index - spec.lookback):index]
        history = jnp.pad(previous, ((spec.lookback - len(previous), 0), (0, 0)))
        cache = model.rebuild_cache(spec, new, history, len(previous))
        actual, _ = model.encode_step(spec, new, cache, obs[index])
        np.testing.assert_allclose(actual, expected[index], atol=2e-6)
