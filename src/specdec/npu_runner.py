"""NPU (Ascend) graph-captured StaticCache stepper.

Drop-in replacement for :class:`specdec.static_runner.StaticModelStepper` on Ascend NPUs.

Why this exists
---------------
On a 910B2 with HuggingFace eager execution, a single decode step costs
``step_ms ≈ 34.6 + 1.15·Φ`` (Φ in billions): the per-token cost is dominated by host-side
dispatch of ~700 small acnnl ops (≈12.5 µs each) rather than by HBM traffic.  A trivial
1-element op costs 12.5 µs eagerly but 0.92 µs inside a captured NPU Graph (13.6×), so a
28-layer 7B step drops from 43 ms to ~10 ms once the whole step is one graph replay.

The CUDA path uses ``torch.compile(mode="reduce-overhead")``; that backend does not exist on
Ascend, so here we capture each fixed ``(1, S)`` step with ``torch.npu.NPUGraph`` and replay
it.  The public API mirrors ``StaticModelStepper`` exactly (``cache_len``, ``reset``,
``rollback_to``, ``forward``, ``register_compiled_shape``, ``_compiled_fns``) so
``SpeculativeDecoder`` / ``VanillaDecoder`` / ``SmallModelDrafter`` work unchanged.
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

        self.cache = StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            device=device,
            dtype=self.model_dtype,
        )
        self.cache_len: int = 0

        # Materialize lazy StaticCache layer buffers once so data_ptr stays permanent across reset().
        with torch.inference_mode():
            dummy_in = torch.zeros((1, 1), dtype=torch.long, device=device)
            dummy_pos = torch.zeros((1,), dtype=torch.long, device=device)
            _ = self.model(
                input_ids=dummy_in,
                past_key_values=self.cache,
                cache_position=dummy_pos,
                use_cache=True,
            )
            self.cache.reset()

        self._static_in: dict[int, torch.Tensor] = {}
        self._static_pos: dict[int, torch.Tensor] = {}
        self._graphs: dict[int, torch.npu.NPUGraph] = {}
        self._graph_logits: dict[int, torch.Tensor] = {}
        # Same attribute name as StaticModelStepper: drafters.py checks `1 in _compiled_fns`.
        self._compiled_fns: dict[int, bool] = {}

        if enable_compile:
            for shape_s in sorted({int(s) for s in compile_shapes if int(s) > 0}):
                self.register_compiled_shape(shape_s)

    # ------------------------------------------------------------------ capture
    def register_compiled_shape(self, seq_len: int) -> None:
        """Capture a fixed-shape ``(1, seq_len)`` step into an NPU Graph (idempotent)."""
        seq_len = int(seq_len)
        if seq_len in self._graphs or seq_len <= 0:
            return

        static_in = torch.zeros((1, seq_len), dtype=torch.long, device=self.device)
        static_pos = torch.zeros((seq_len,), dtype=torch.long, device=self.device)

        model_ref, cache_ref = self.model, self.cache

        def _step(inp: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            out = model_ref(
                input_ids=inp,
                past_key_values=cache_ref,
                cache_position=pos,
                use_cache=True,
            )
            return out.logits

        # Warm up on the *current* stream: a detached side stream would still be alive at
        # capture_end and ACL rejects it ("capture model contains a stream that was not joined").
        with torch.inference_mode():
            for _ in range(self._warmup_iters):
                _ = _step(static_in, static_pos)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        captured = None
        # ACL rejects captures that contain work on streams it considers "not joined" to the
        # capture stream; aclnn occasionally dispatches internal work on a helper stream, so we
        # first try a strict capture on the current stream, then fall back to relaxed mode.
        for kwargs in (
            {"stream": torch.npu.current_stream()},
            {"stream": torch.npu.current_stream(), "capture_error_mode": "relaxed"},
            {"capture_error_mode": "relaxed"},
        ):
            graph = torch.npu.NPUGraph()
            try:
                with torch.inference_mode(), torch.npu.graph(graph, **kwargs):
                    captured = _step(static_in, static_pos)
                self._capture_mode = str(kwargs)
                break
            except RuntimeError as exc:  # pragma: no cover - depends on CANN version
                captured = None
                last_exc = exc
        if captured is None:
            raise RuntimeError(f"NPU graph capture failed for shape {seq_len}") from last_exc
        torch.npu.synchronize()
        logits = captured

        self._static_in[seq_len] = static_in
        self._static_pos[seq_len] = static_pos
        self._graphs[seq_len] = graph
        self._graph_logits[seq_len] = logits
        self._compiled_fns[seq_len] = True
        self.cache.reset()
        self.cache_len = 0

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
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

        cache_pos = torch.arange(
            self.cache_len, self.cache_len + seq_len, dtype=torch.long, device=self.device
        )
        self.cache_len += seq_len

        graph = self._graphs.get(seq_len)
        if graph is not None:
            self._static_in[seq_len].copy_(input_ids_2d)
            self._static_pos[seq_len].copy_(cache_pos)
            graph.replay()
            # Static tensors are overwritten by the next replay, so hand the caller a private copy.
            return self._graph_logits[seq_len][0].clone()

        outputs = self.model(
            input_ids=input_ids_2d,
            past_key_values=self.cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        return outputs.logits[0]
