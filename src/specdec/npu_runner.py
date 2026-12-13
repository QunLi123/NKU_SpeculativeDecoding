"""NPU (Ascend) graph-captured StaticCache stepper.

Drop-in replacement for :class:`specdec.static_runner.StaticModelStepper` on Ascend NPUs.

Why this exists
---------------
On a 910B2 a HuggingFace eager decode step costs ``step_ms ≈ 34.6 + 1.15·Φ`` (Φ in billions):
the per-token cost is host-side dispatch of ~700 acnnl ops (≈12.5 µs each), not HBM traffic.
Plain kernel capture already gives 0.92 µs/op (13.6×), so collapsing a whole step into one
NPU Graph replay is the only way to make speculative decoding profitable on this device.

Why it needs a hand-written step instead of ``model(...)``
--------------------------------------------------------
Capturing ``Qwen2ForCausalLM.forward`` fails on CANN 8.3.RC1 / torch_npu 2.6. Bisecting the
forward (``experiments/graph_bisect.py``, ``experiments/graph_trace.py``) shows that
``embed_tokens``, ``norm``, ``mlp``, attention with a ``StaticCache`` (including its
``index_copy_`` write) and ``lm_head`` all capture fine; the offender is
``create_causal_mask`` inside ``Qwen2Model.forward``, which materialises a CPU tensor and
moves it to the device (host→device memcpy inside the capture region → ACL ``aclrtMemcpy
107030`` / ``107027``).

:meth:`NpuGraphStepper._step` therefore runs ``embed → layers → norm → lm_head`` directly with
a **pre-built static 4-D attention mask**. The mask and the ``cache_position`` buffer are
refreshed *outside* the graph each step (a few slice writes), while the graph reads whatever
is in those fixed-address buffers at replay time — that is what keeps ``cache_position``
dynamic, so one captured graph serves every decode position.

The ``(L-1)`` rollback stays O(1): only the int cursor moves; stale KV slots are masked out by
the refreshed mask and overwritten on the next pass. Public API mirrors ``StaticModelStepper``
(``cache_len`` / ``reset`` / ``rollback_to`` / ``forward`` / ``register_compiled_shape`` /
``_compiled_fns``) so ``SpeculativeDecoder`` / ``VanillaDecoder`` / ``SmallModelDrafter`` work
unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from transformers.cache_utils import StaticCache


class NpuGraphStepper:
    """Pre-allocated StaticCache runner with O(1) rollback and NPU Graph replay."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        max_cache_len: int = 2048,
        enable_compile: bool = True,
        compile_shapes: Iterable[int] = (1,),
        warmup_iters: int = 3,
    ) -> None:
        self.model = model
        self.device = device
        self.max_cache_len = max_cache_len
        self.model_dtype = next(model.parameters()).dtype
        self._warmup_iters = warmup_iters
        self._min_value = torch.finfo(self.model_dtype).min

        self.cache = StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            device=device,
            dtype=self.model_dtype,
        )
        self.cache_len: int = 0

        # Materialise lazy StaticCache buffers once so data_ptr stays permanent across reset().
        with torch.inference_mode():
            self.cache.reset()
            _ = self._step(
                torch.zeros((1, 1), dtype=torch.long, device=device),
                torch.zeros((1,), dtype=torch.long, device=device),
                self._make_mask(1, 0),
            )
            self.cache.reset()

        self._static_in: dict[int, torch.Tensor] = {}
        self._static_pos: dict[int, torch.Tensor] = {}
        self._static_mask: dict[int, torch.Tensor] = {}
        self._mask_rows: dict[int, torch.Tensor] = {}
        self._mask_cols: dict[int, torch.Tensor] = {}
        # 0-dim scalars reused by the vectorised mask refresh (avoid per-step allocations)
        self._zero = torch.zeros((), dtype=self.model_dtype, device=device)
        self._min = torch.full((), self._min_value, dtype=self.model_dtype, device=device)
        self._graphs: dict[int, torch.npu.NPUGraph] = {}
        self._graph_logits: dict[int, torch.Tensor] = {}
        # Same attribute name as StaticModelStepper: drafters.py checks `1 in _compiled_fns`.
        self._compiled_fns: dict[int, bool] = {}

        if enable_compile:
            for shape_s in sorted({int(s) for s in compile_shapes if int(s) > 0}):
                self.register_compiled_shape(shape_s)

    # ------------------------------------------------------------------ internals
    def _make_mask(self, seq_len: int, start: int) -> torch.Tensor:
        """Build ``(1, 1, S, max_cache_len)`` causal mask valid for cache positions ``start..start+S-1``."""
        mask = torch.full(
            (1, 1, seq_len, self.max_cache_len), self._min_value, dtype=self.model_dtype, device=self.device
        )
        for i in range(seq_len):
            mask[0, 0, i, : start + i + 1] = 0.0
        return mask

    def _refresh_mask(self, seq_len: int, start: int) -> None:
        """Rewrite the static mask buffer in place with 3 kernels (was 2*S slice launches).

        Row ``i`` of the ``(1, 1, S, max_cache_len)`` mask keeps columns ``j <= start+i`` and
        masks the rest, i.e. exactly the causal window for cache positions ``start..start+S-1``.
        """
        mask = self._static_mask[seq_len]
        valid = self._mask_cols[seq_len] <= (self._mask_rows[seq_len] + start)
        mask[0, 0].copy_(torch.where(valid, self._zero, self._min))

    def _step(self, input_ids: torch.Tensor, cache_position: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """One prefill/verify pass: embed -> layers -> norm -> lm_head (no causal-mask construction)."""
        model = self.model
        hidden = model.model.embed_tokens(input_ids)
        position_embeddings = model.model.rotary_emb(hidden, cache_position.unsqueeze(0))
        for layer in model.model.layers:
            out = layer(
                hidden_states=hidden,
                attention_mask=mask,
                position_ids=None,
                past_key_values=self.cache,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
        return model.lm_head(model.model.norm(hidden))

    # ------------------------------------------------------------------ capture
    def register_compiled_shape(self, seq_len: int) -> None:
        """Capture a fixed-shape ``(1, seq_len)`` step into an NPU Graph (idempotent)."""
        seq_len = int(seq_len)
        if seq_len in self._graphs or seq_len <= 0:
            return

        static_in = torch.zeros((1, seq_len), dtype=torch.long, device=self.device)
        static_pos = torch.zeros((seq_len,), dtype=torch.long, device=self.device)
        static_mask = self._make_mask(seq_len, 0)
        self._mask_rows[seq_len] = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(1)
        self._mask_cols[seq_len] = torch.arange(
            self.max_cache_len, dtype=torch.long, device=self.device
        ).unsqueeze(0)

        # Warm up on the current stream; a detached side stream would still be alive at
        # capture_end and ACL rejects it ("capture model contains a stream that was not joined").
        with torch.inference_mode():
            for _ in range(self._warmup_iters):
                self.cache.reset()
                _ = self._step(static_in, static_pos, static_mask)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        try:
            with torch.inference_mode():
                self.cache.reset()
            with torch.inference_mode(), torch.npu.graph(graph):
                logits = self._step(static_in, static_pos, static_mask)
        except RuntimeError as exc:
            raise RuntimeError(
                f"NPU graph capture failed for shape (1,{seq_len}). See NPU_PORT.md §7: the "
                "hand-written step is required because create_causal_mask is not capturable."
            ) from exc
        torch.npu.synchronize()

        self._static_in[seq_len] = static_in
        self._static_pos[seq_len] = static_pos
        self._static_mask[seq_len] = static_mask
        self._graphs[seq_len] = graph
        self._graph_logits[seq_len] = logits
        self._compiled_fns[seq_len] = True
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        # The cache buffers are created under inference_mode, so they may only be mutated there.
        with torch.inference_mode():
            self.cache.reset()
        self.cache_len = 0

    def rollback_to(self, prefix_len: int) -> None:
        if prefix_len <= 0:
            self.reset()
        elif self.cache_len > prefix_len:
            self.cache_len = prefix_len

    # ------------------------------------------------------------------ run
    @torch.inference_mode()
    def forward(self, input_ids_2d: torch.Tensor) -> torch.Tensor:
        """Advance the KV cache by ``S = input_ids_2d.shape[1]`` tokens; return ``[S, V]`` logits."""
        seq_len = int(input_ids_2d.shape[1])
        if self.cache_len + seq_len > self.max_cache_len:
            raise RuntimeError(
                f"Sequence length ({self.cache_len + seq_len}) exceeds max_cache_len ({self.max_cache_len})."
            )

        start = self.cache_len
        cache_pos = torch.arange(start, start + seq_len, dtype=torch.long, device=self.device)
        self.cache_len += seq_len

        graph = self._graphs.get(seq_len)
        if graph is not None:
            self._static_in[seq_len].copy_(input_ids_2d)
            self._static_pos[seq_len].copy_(cache_pos)
            self._refresh_mask(seq_len, start)
            graph.replay()
            # Static tensors are overwritten by the next replay, so hand the caller a private copy.
            return self._graph_logits[seq_len][0].clone()

        mask = self._make_mask(seq_len, start)
        return self._step(input_ids_2d, cache_pos, mask)[0]
