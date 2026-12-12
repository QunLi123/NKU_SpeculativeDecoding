"""Autoregressive KV-cache baseline decoder (no drafting, identical forward harness)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import torch

from .kv_cache import create_kv_cache
from .static_runner import StaticModelStepper
from .types import GenerationOutput, StepTrace
from .utils import (
    extract_eos_token_ids,
    logits_to_probs,
    make_rng,
    sample_from_probs,
    synchronize_device,
)


class VanillaDecoder:
    """Standard token-by-token autoregressive decoder with incremental KV-cache.

    Implemented directly over raw `model(..., past_key_values=..., use_cache=True)` calls
    (never `model.generate`) to serve as a strict apples-to-apples baseline for speculative decoding.
    """

    def __init__(
        self,
        target_model: Any,
        tokenizer: Any,
        device: torch.device | None = None,
        use_static_cache: bool = False,
        compile_model: bool = False,
        max_cache_len: int = 2048,
        stepper: StaticModelStepper | None = None,
    ) -> None:
        self.target_model = target_model
        self.tokenizer = tokenizer
        self.device = device or next(target_model.parameters()).device
        self.eos_token_ids = extract_eos_token_ids(tokenizer, target_model)
        if stepper is not None:
            self.stepper: StaticModelStepper | None = stepper
            if compile_model:
                self.stepper.register_compiled_shape(1)
        elif use_static_cache or compile_model:
            self.stepper = StaticModelStepper(
                model=target_model,
                device=self.device,
                max_cache_len=max_cache_len,
                enable_compile=compile_model,
                compile_shapes=(1,),
            )
        else:
            self.stepper = None

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        seed: int | None = None,
    ) -> Iterator[StepTrace | GenerationOutput]:
        """Stream one token per forward pass, yielding StepTrace items followed by GenerationOutput."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty.")

        generator = make_rng(self.device, seed) if temperature > 0.0 else None

        cache = None if self.stepper is not None else create_kv_cache()
        if self.stepper is not None:
            self.stepper.reset()
        output_ids: list[int] = []
        traces: list[StepTrace] = []
        target_passes = 0

        synchronize_device(self.device)
        t_start = time.perf_counter()
        ttft_sec = 0.0

        next_input = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        for step_idx in range(max_new_tokens):
            step_t0 = time.perf_counter()
            if self.stepper is not None:
                logits_2d = self.stepper.forward(next_input)
                last_logits = logits_2d[-1, :]
            else:
                outputs = self.target_model(
                    input_ids=next_input,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = outputs.past_key_values
                last_logits = outputs.logits[0, -1, :]
            target_passes += 1
            if temperature <= 0.0:
                tok_tensor = torch.argmax(last_logits, dim=-1).to(dtype=torch.long).view(1, 1)
                token_id = int(tok_tensor.item())
            else:
                probs = logits_to_probs(last_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                token_id = sample_from_probs(probs, generator=generator)
                tok_tensor = torch.tensor([[token_id]], dtype=torch.long, device=self.device)

            if step_idx == 0:
                synchronize_device(self.device)
                now = time.perf_counter()
                ttft_sec = now - t_start
            else:
                now = time.perf_counter()

            output_ids.append(token_id)
            trace = StepTrace(
                step_idx=step_idx,
                draft_tokens=[],
                accepted_tokens=[],
                final_token=token_id,
                all_drafts_accepted=False,
                step_latency_sec=now - step_t0,
            )
            traces.append(trace)
            yield trace

            if stop_on_eos and token_id in self.eos_token_ids:
                break

            next_input = tok_tensor

        synchronize_device(self.device)
        elapsed_sec = time.perf_counter() - t_start
        text = (
            self.tokenizer.decode(output_ids, skip_special_tokens=True)
            if self.tokenizer is not None
            else ""
        )

        yield GenerationOutput(
            method="vanilla",
            prompt_ids=list(prompt_ids),
            output_ids=output_ids,
            text=text,
            elapsed_sec=elapsed_sec,
            ttft_sec=ttft_sec,
            target_forward_passes=target_passes,
            draft_forward_passes=0,
            total_drafted_tokens=0,
            total_accepted_tokens=0,
            all_accepted_steps=0,
            total_steps=len(traces),
            traces=traces,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        seed: int | None = None,
    ) -> GenerationOutput:
        """Run complete vanilla autoregressive generation and return final metrics."""
        final_output: GenerationOutput | None = None
        for item in self.generate_stream(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_on_eos=stop_on_eos,
            seed=seed,
        ):
            if isinstance(item, GenerationOutput):
                final_output = item
        assert final_output is not None
        return final_output
