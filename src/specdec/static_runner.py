"""Zero-copy O(1)-rollback StaticCache stepper with optional fixed-shape CUDA Graph compilation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from transformers.cache_utils import StaticCache


class StaticModelStepper:
    """Pre-allocated StaticCache runner supporting O(1) speculative rollback and CUDA Graphs.

    Unlike `DynamicCache` (which executes `torch.cat` across every layer on every token),
    `StaticModelStepper` writes KV states in-place into fixed-address buffers and rolls back
    rejected speculative tokens in O(1) time by rewinding an integer cursor `cache_len`.
    Fixed decode shapes (e.g. `S = 1` for drafting/vanilla, `S = K + 1` for parallel target
    verification) can be compiled into single-launch CUDA Graphs via `torch.compile`.
    """

    def __init__(
        self,
        model: Any,
        device: torch.device,
        max_cache_len: int = 2048,
        enable_compile: bool = False,
        compile_shapes: Iterable[int] = (1,),
    ) -> None:
        self.model = model
        self.device = device
        self.max_cache_len = max_cache_len
        self.model_dtype = next(model.parameters()).dtype

        self.cache = StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            device=device,
            dtype=self.model_dtype,
        )
        self.cache_len: int = 0

        # Materialize lazy StaticCache layer buffers once so data_ptr addresses remain permanent across reset().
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
        self._compiled_fns: dict[int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {}

        if enable_compile and device.type == "cuda":
            for shape_s in sorted(set(int(s) for s in compile_shapes if int(s) > 0)):
                self.register_compiled_shape(shape_s)

    def register_compiled_shape(self, seq_len: int) -> None:
        """Register and compile a fixed-shape `(1, seq_len)` forward step for CUDA Graph capture."""
        if seq_len in self._compiled_fns or self.device.type != "cuda":
            return

        self._static_in[seq_len] = torch.zeros((1, seq_len), dtype=torch.long, device=self.device)
        self._static_pos[seq_len] = torch.zeros((seq_len,), dtype=torch.long, device=self.device)

        model_ref = self.model
        cache_ref = self.cache

        def _fixed_step(inp: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            out = model_ref(
                input_ids=inp,
                past_key_values=cache_ref,
                cache_position=pos,
                use_cache=True,
            )
            return out.logits[0]

        self._compiled_fns[seq_len] = torch.compile(
            _fixed_step,
            mode="reduce-overhead",
            fullgraph=False,
        )

    def reset(self) -> None:
        """Reset KV-cache contents and cursor in-place without reallocating GPU memory."""
        self.cache.reset()
        self.cache_len = 0

    def rollback_to(self, prefix_len: int) -> None:
        """Rewind valid KV-cache cursor in O(1) time (causal mask ignores positions > cache_position)."""
        if prefix_len <= 0:
            self.reset()
        elif self.cache_len > prefix_len:
            self.cache_len = prefix_len

    @torch.inference_mode()
    def forward(self, input_ids_2d: torch.Tensor) -> torch.Tensor:
        """Advance KV-cache by `S = input_ids_2d.shape[1]` tokens and return `[S, V]` logits."""
        seq_len = int(input_ids_2d.shape[1])
        if self.cache_len + seq_len > self.max_cache_len:
            raise RuntimeError(
                f"Sequence length ({self.cache_len + seq_len}) exceeds StaticCache max_cache_len ({self.max_cache_len})."
            )

        cache_pos = torch.arange(
            self.cache_len,
            self.cache_len + seq_len,
            dtype=torch.long,
            device=self.device,
        )
        self.cache_len += seq_len

        compiled_fn = self._compiled_fns.get(seq_len)
        if compiled_fn is not None:
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            self._static_in[seq_len].copy_(input_ids_2d)
            self._static_pos[seq_len].copy_(cache_pos)
            logits = compiled_fn(self._static_in[seq_len], self._static_pos[seq_len])
            return logits.clone()

        outputs = self.model(
            input_ids=input_ids_2d,
            past_key_values=self.cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        return outputs.logits[0]
