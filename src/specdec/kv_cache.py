"""KV-cache creation, inspection, and exact prefix truncation utilities."""

from __future__ import annotations

from typing import Any
from transformers.cache_utils import DynamicCache


def create_kv_cache() -> DynamicCache:
    """Create a fresh empty DynamicCache for incremental autoregressive decoding."""
    return DynamicCache()


def get_cache_seq_length(cache: Any) -> int:
    """Return the number of cached token positions in past_key_values."""
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        return int(cache[0][0].shape[-2])
    return 0


def crop_kv_cache(cache: Any, max_length: int) -> Any:
    """Truncate KV-cache in-place (or via slicing) to keep strictly `max_length` prefix tokens.

    Restores the (L - 1) prefix invariant after speculative rejection without recomputing prefixes.
    """
    if max_length <= 0 or cache is None:
        return create_kv_cache()

    current_len = get_cache_seq_length(cache)
    if current_len <= max_length:
        return cache

    if hasattr(cache, "crop"):
        cache.crop(max_length)
        return cache

    if isinstance(cache, tuple):
        return tuple(
            (layer_k[..., :max_length, :], layer_v[..., :max_length, :])
            for layer_k, layer_v in cache
        )

    raise TypeError(f"Unsupported KV-cache type for cropping: {type(cache)!r}")
