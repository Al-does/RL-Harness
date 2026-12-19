"""Pre-LayerNorm RoPE actor-critic with banded causal attention.

Each layer sees the current observation and up to context_len previous
positions. The receptive field grows with depth. Replay the last lookback
raw observations to refresh memory when parameters change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .models import ModelOutput


@dataclass(frozen=True)
class TransformerActorCritic:
    obs_dim: int
    num_actions: int
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    context_len: int = 32

    def __post_init__(self) -> None:
        if min(self.obs_dim, self.num_actions, self.d_model, self.n_layers,
               self.n_heads, self.context_len) < 1:
            raise ValueError("transformer dimensions must be positive")
        if self.d_model % self.n_heads or (self.d_model // self.n_heads) % 2:
            raise ValueError("d_model / n_heads must be an even integer")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def lookback(self) -> int:
        return self.n_layers * self.context_len

    def init(self, key):
        return init_params(self, key)

    def initial_memory(self, batch_size):
        return jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (batch_size, *leaf.shape)),
            empty_cache(self),
        )

    def rebuild_memory(self, params, history, lengths):
        return jax.vmap(lambda obs, n: rebuild_cache(self, params, obs, n))(
            history, lengths
        )

    def step(self, params, memory, obs):
        embedding, memory = jax.vmap(
            lambda cache, row: encode_step(self, params, cache, row)
        )(memory, obs)
        return ModelOutput(*heads(params, embedding), embedding), memory

    def sequence(self, params, obs, episode_id):
        embedding = jax.vmap(
            lambda rows, ids: encode_window(self, params, rows, ids)
        )(obs, episode_id)
        return ModelOutput(*heads(params, embedding), embedding)


def _linear(key: jax.Array, fan_in: int, fan_out: int) -> dict[str, jax.Array]:
    bound = 1.0 / math.sqrt(fan_in)
    w_key, b_key = jax.random.split(key)
    return {
        "w": jax.random.uniform(w_key, (fan_in, fan_out), minval=-bound, maxval=bound),
        "b": jax.random.uniform(b_key, (fan_out,), minval=-bound, maxval=bound),
    }


def _layer_norm_params(width: int) -> dict[str, jax.Array]:
    return {"scale": jnp.ones(width), "bias": jnp.zeros(width)}


def init_params(spec: TransformerActorCritic, key: jax.Array) -> dict:
    """PyTorch-default (Kaiming-uniform) initialisation."""

    d = spec.d_model
    keys = jax.random.split(key, 3 + 4 * spec.n_layers)
    blocks = []
    for layer in range(spec.n_layers):
        k0, k1, k2, k3 = keys[3 + 4 * layer : 7 + 4 * layer]
        blocks.append(
            {
                "ln1": _layer_norm_params(d),
                "qkv": _linear(k0, d, 3 * d),
                "proj": _linear(k1, d, d),
                "ln2": _layer_norm_params(d),
                "fc1": _linear(k2, d, 4 * d),
                "fc2": _linear(k3, 4 * d, d),
            }
        )
    return {
        "input": _linear(keys[0], spec.obs_dim, d),
        "blocks": blocks,
        "final_norm": _layer_norm_params(d),
        "policy": _linear(keys[1], d, spec.num_actions),
        "value": _linear(keys[2], d, 1),
    }


def _dense(p, x):
    return x @ p["w"] + p["b"]


def _layer_norm(p, x, eps: float = 1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * p["scale"] + p["bias"]


def _rope(x: jax.Array, positions: jax.Array) -> jax.Array:
    """Rotate interleaved (even, odd) pairs; x is (..., length, head_dim)."""

    half = x.shape[-1] // 2
    inv_freq = 1.0 / (10000.0 ** (jnp.arange(half, dtype=jnp.float32) / half))
    angles = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = jnp.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1)
    return rotated.reshape(x.shape)


def _mlp(block, x):
    hidden = jax.nn.gelu(
        _dense(block["fc1"], _layer_norm(block["ln2"], x)), approximate=False
    )
    return x + _dense(block["fc2"], hidden)


def _project(spec, block, x):
    normalized = _layer_norm(block["ln1"], x)
    qkv = _dense(block["qkv"], normalized)
    return tuple(
        part.reshape(-1, spec.n_heads, spec.head_dim).transpose(1, 0, 2)
        for part in jnp.split(qkv, 3, axis=-1)
    )


def _attend(spec, block, x, query, keys, values, mask):
    # The current queries always occupy the last slots in the key window.
    positions = jnp.arange(keys.shape[1])
    query = _rope(query, positions[-query.shape[1]:])
    keys = _rope(keys, positions)
    scores = (query @ keys.swapaxes(-2, -1)) / math.sqrt(spec.head_dim)
    weights = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    output = (weights @ values).swapaxes(0, 1).reshape(x.shape)
    return _mlp(block, x + _dense(block["proj"], output))


def heads(params: dict, embedding: jax.Array) -> tuple[jax.Array, jax.Array]:
    logits = _dense(params["policy"], embedding)
    value = _dense(params["value"], embedding)[..., 0]
    return logits, value


def encode_window(
    spec: TransformerActorCritic,
    params: dict,
    obs: jax.Array,
    episode_ids: jax.Array,
) -> jax.Array:
    """Embeddings for one env's sequence ``obs`` (L, obs_dim).

    Positions attend to at most ``context_len`` earlier positions with the same
    episode id. Entries with episode id ``-1`` are padding.
    """

    embeddings, _ = _window(spec, params, obs, episode_ids)
    return embeddings


def _window(spec, params, obs, episode_ids):
    length = obs.shape[0]
    index = jnp.arange(length)
    band = (index[None, :] <= index[:, None]) & (
        index[:, None] - index[None, :] <= spec.context_len
    )
    same = (episode_ids[:, None] == episode_ids[None, :]) & (episode_ids[None, :] >= 0)
    mask = (band & same) | jnp.eye(length, dtype=bool)
    x = _dense(params["input"], obs)
    new_k, new_v = [], []
    for block in params["blocks"]:
        q, k, v = _project(spec, block, x)
        new_k.append(k[:, -spec.context_len:])
        new_v.append(v[:, -spec.context_len:])
        x = _attend(spec, block, x, q, k, v, mask)
    return _layer_norm(params["final_norm"], x), (new_k, new_v)


class KVCache(NamedTuple):
    k: jax.Array  # (layers, heads, context_len, head_dim), unrotated
    v: jax.Array
    length: jax.Array  # number of valid trailing slots


def empty_cache(spec: TransformerActorCritic) -> KVCache:
    shape = (spec.n_layers, spec.n_heads, spec.context_len, spec.head_dim)
    return KVCache(jnp.zeros(shape), jnp.zeros(shape), jnp.int32(0))


def rebuild_cache(spec: TransformerActorCritic, params: dict, history, length) -> KVCache:
    """Replay right-aligned raw history from the current episode in parallel."""
    if history.shape != (spec.lookback, spec.obs_dim):
        raise ValueError("history must have shape (lookback, obs_dim)")
    valid = jnp.arange(spec.lookback) >= spec.lookback - length
    _, (keys, values) = _window(spec, params, history, jnp.where(valid, 0, -1))
    return KVCache(
        jnp.stack(keys), jnp.stack(values), jnp.minimum(length, spec.context_len)
    )


def encode_step(
    spec: TransformerActorCritic, params: dict, cache: KVCache, obs: jax.Array
) -> tuple[jax.Array, KVCache]:
    """Advance one stream. Reset the cache at each episode boundary."""
    valid = jnp.arange(spec.context_len + 1) >= spec.context_len - cache.length
    x = _dense(params["input"], obs)[None, :]
    new_k, new_v = [], []
    for layer, block in enumerate(params["blocks"]):
        q, k, v = _project(spec, block, x)
        keys = jnp.concatenate([cache.k[layer], k], axis=1)
        values = jnp.concatenate([cache.v[layer], v], axis=1)
        x = _attend(spec, block, x, q, keys, values, valid)
        new_k.append(keys[:, 1:])
        new_v.append(values[:, 1:])
    length = jnp.minimum(cache.length + 1, spec.context_len)
    return _layer_norm(params["final_norm"], x)[0], KVCache(
        jnp.stack(new_k), jnp.stack(new_v), length
    )
