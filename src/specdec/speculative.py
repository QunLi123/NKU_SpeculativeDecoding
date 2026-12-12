"""Lossless speculative decoding verification loop (greedy & rejection sampling)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F

from .drafters import BaseDrafter
from .kv_cache import create_kv_cache, crop_kv_cache, get_cache_seq_length
from .static_runner import StaticModelStepper
from .types import GenerationOutput, StepTrace
from .utils import (
    extract_eos_token_ids,
    logits_to_probs,
    make_rng,
    point_mass_residual_probs,
    residual_probs,
    sample_from_probs,
    synchronize_device,
)


class SpeculativeDecoder:
    """From-scratch speculative decoding engine with exact KV-cache prefix rollback.

    Maintains the `(L - 1)` KV-cache prefix invariant across rounds:
    When `committed_ids` has length `L`, both target and draft KV-caches hold at most
    the first `L - 1` tokens, so each verification step runs a single parallel forward pass
    on `[committed_ids[-1], draft_1, ..., draft_m]` without ever recomputing cached prefixes.
    """

    def __init__(
        self,
        target_model: Any,
        drafter: BaseDrafter,
        tokenizer: Any = None,
        device: torch.device | None = None,
        use_static_cache: bool = False,
        compile_model: bool = False,
        max_cache_len: int = 2048,
        compile_k_values: tuple[int, ...] = (5,),
        stepper: StaticModelStepper | None = None,
    ) -> None:
        self.target_model = target_model
        self.drafter = drafter
        self.tokenizer = tokenizer
        self.device = device or next(target_model.parameters()).device
        self.eos_token_ids = extract_eos_token_ids(tokenizer, target_model)
        self.compile_model = compile_model
        shapes = tuple(sorted({1, *(kv + 1 for kv in compile_k_values if kv >= 0)}))
        if stepper is not None:
            self.stepper: StaticModelStepper | None = stepper
            if compile_model:
                for sh in shapes:
                    self.stepper.register_compiled_shape(sh)
        elif use_static_cache or compile_model:
            self.stepper = StaticModelStepper(
                model=target_model,
                device=self.device,
                max_cache_len=max_cache_len,
                enable_compile=compile_model,
                compile_shapes=shapes,
            )
        else:
            self.stepper = None

    @staticmethod
    def _align_draft_probs(draft_probs_row: torch.Tensor, target_vocab_size: int) -> torch.Tensor:
        """Align draft probability vector to target vocab size (e.g. padded lm_head rows)."""
        v_draft = draft_probs_row.shape[-1]
        if v_draft == target_vocab_size:
            return draft_probs_row
        if v_draft < target_vocab_size:
            return F.pad(draft_probs_row, (0, target_vocab_size - v_draft), value=0.0)
        sliced = draft_probs_row[:target_vocab_size]
        total = sliced.sum()
        return sliced / total if float(total.item()) > 1e-12 else sliced

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        k: int = 5,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        seed: int | None = None,
    ) -> Iterator[StepTrace | GenerationOutput]:
        """Stream speculative verification rounds, yielding StepTrace items then GenerationOutput."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty.")
        if k < 0:
            raise ValueError("Draft length k must be >= 0.")

        generator = make_rng(self.device, seed) if temperature > 0.0 else None

        self.drafter.reset()
        target_cache = None if self.stepper is not None else create_kv_cache()
        if self.stepper is not None:
            self.stepper.reset()
            if self.compile_model:
                self.stepper.register_compiled_shape(k + 1)

        committed_ids = list(prompt_ids)
        output_ids: list[int] = []
        traces: list[StepTrace] = []

        target_passes = 0
        draft_passes = 0
        total_drafted = 0
        total_accepted = 0
        all_accepted_steps = 0

        target_vocab_size: int | None = getattr(
            getattr(self.target_model, "config", None), "vocab_size", None
        )

        synchronize_device(self.device)
        t_start = time.perf_counter()
        ttft_sec = 0.0
        step_idx = 0

        while len(output_ids) < max_new_tokens:
            step_t0 = time.perf_counter()
            remaining = max_new_tokens - len(output_ids)
            # Propose at most (remaining - 1) draft tokens so (accepted + 1) <= remaining.
            step_k = min(k, remaining - 1)

            proposal = self.drafter.propose(
                committed_ids=committed_ids,
                k=step_k,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_ids=self.eos_token_ids,
                stop_on_eos=stop_on_eos,
                target_vocab_size=target_vocab_size,
                generator=generator,
            )
            draft_tokens = proposal.token_ids
            m = len(draft_tokens)
            draft_passes += proposal.forward_passes
            total_drafted += m

            # Single parallel target forward pass over unfed committed tokens + m draft tokens.
            target_cache_len = (
                self.stepper.cache_len if self.stepper is not None else get_cache_seq_length(target_cache)
            )
            unfed_committed = committed_ids[target_cache_len:]
            verify_ids = [*unfed_committed, *draft_tokens]
            verify_input = torch.tensor([verify_ids], dtype=torch.long, device=self.device)

            if self.stepper is not None:
                logits_2d = self.stepper.forward(verify_input)
                verify_logits = logits_2d[-(m + 1) :, :]
            else:
                outputs = self.target_model(
                    input_ids=verify_input,
                    past_key_values=target_cache,
                    use_cache=True,
                )
                target_cache = outputs.past_key_values
                verify_logits = outputs.logits[0, -(m + 1) :, :]
            target_passes += 1
            v_target = verify_logits.shape[-1]
            target_vocab_size = v_target

            accepted_tokens: list[int] = []
            all_accepted = True
            final_token: int = -1

            if temperature <= 0.0:
                # Deterministic greedy verification: exact token-by-token argmax matching.
                greedy_preds = torch.argmax(verify_logits, dim=-1).tolist()
                for i in range(m):
                    target_tok = int(greedy_preds[i])
                    if draft_tokens[i] == target_tok:
                        accepted_tokens.append(draft_tokens[i])
                    else:
                        final_token = target_tok
                        all_accepted = False
                        break
                if all_accepted:
                    final_token = int(greedy_preds[m])
            else:
                # Lossless speculative sampling (Leviathan et al., 2023; Chen et al., 2023).
                target_probs_all = logits_to_probs(
                    verify_logits, temperature=temperature, top_k=top_k, top_p=top_p
                )
                if m > 0:
                    idx_range = torch.arange(m, device=target_probs_all.device)
                    d_tensor = torch.tensor(draft_tokens, dtype=torch.long, device=target_probs_all.device)
                    p_sel_raw = target_probs_all[idx_range, d_tensor.clamp(max=v_target - 1)].tolist()
                    if proposal.is_point_mass:
                        q_sel_raw = [1.0] * m
                    else:
                        assert proposal.probs is not None
                        v_draft = proposal.probs.shape[-1]
                        d_draft_idx = d_tensor.to(proposal.probs.device).clamp(max=v_draft - 1)
                        idx_draft = torch.arange(m, device=proposal.probs.device)
                        q_sel_raw = proposal.probs[idx_draft, d_draft_idx].tolist()
                    coin_dev = generator.device if generator is not None else target_probs_all.device
                    coins = torch.rand(m, device=coin_dev, generator=generator).tolist()
                else:
                    p_sel_raw, q_sel_raw, coins = [], [], []

                for i in range(m):
                    d_tok = draft_tokens[i]
                    p_i = target_probs_all[i]
                    p_val = float(p_sel_raw[i]) if d_tok < v_target else 0.0
                    if proposal.is_point_mass:
                        q_val = 1.0
                    else:
                        assert proposal.probs is not None
                        q_val = float(q_sel_raw[i]) if d_tok < proposal.probs.shape[-1] else 0.0

                    accept_prob = 1.0 if q_val <= 0.0 and p_val > 0.0 else min(1.0, p_val / max(q_val, 1e-12))
                    coin = float(coins[i])

                    if coin < accept_prob:
                        accepted_tokens.append(d_tok)
                    else:
                        if proposal.is_point_mass:
                            res_dist = point_mass_residual_probs(p_i, d_tok)
                        else:
                            assert proposal.probs is not None
                            q_row = self._align_draft_probs(proposal.probs[i].to(p_i.device), v_target)
                            res_dist = residual_probs(p_i, q_row)
                        final_token = sample_from_probs(res_dist, generator=generator)
                        all_accepted = False
                        break

                if all_accepted:
                    final_token = sample_from_probs(target_probs_all[m], generator=generator)

            # Clip emitted sequence at first EOS (if stop_on_eos) so output matches vanilla EOS rule.
            raw_emitted = [*accepted_tokens, final_token]
            emitted: list[int] = []
            hit_eos = False
            for tok in raw_emitted:
                emitted.append(tok)
                if stop_on_eos and tok in self.eos_token_ids:
                    hit_eos = True
                    break

            # Count strictly the accepted draft tokens that were actually emitted before any EOS cut.
            effective_accepted = emitted[:-1] if len(emitted) <= len(accepted_tokens) else accepted_tokens
            effective_final = emitted[-1]
            effective_all_accepted = (m > 0) and (len(effective_accepted) == m) and all_accepted

            total_accepted += len(effective_accepted)
            if effective_all_accepted:
                all_accepted_steps += 1

            committed_ids.extend(emitted)
            output_ids.extend(emitted)

            # Restore the (L_new - 1) KV-cache prefix invariant on both target and draft caches.
            desired_cache_len = len(committed_ids) - 1
            if self.stepper is not None:
                self.stepper.rollback_to(desired_cache_len)
            else:
                target_cache = crop_kv_cache(target_cache, desired_cache_len)
            self.drafter.rollback_to(desired_cache_len)

            if step_idx == 0:
                synchronize_device(self.device)
                now = time.perf_counter()
                ttft_sec = now - t_start
            else:
                now = time.perf_counter()

            trace = StepTrace(
                step_idx=step_idx,
                draft_tokens=draft_tokens,
                accepted_tokens=effective_accepted,
                final_token=effective_final,
                all_drafts_accepted=effective_all_accepted,
                step_latency_sec=now - step_t0,
            )
            traces.append(trace)
            yield trace

            step_idx += 1
            if hit_eos:
                break

        synchronize_device(self.device)
        elapsed_sec = time.perf_counter() - t_start
        text = (
            self.tokenizer.decode(output_ids, skip_special_tokens=True)
            if self.tokenizer is not None
            else ""
        )

        yield GenerationOutput(
            method=f"speculative_{self.drafter.name}",
            prompt_ids=list(prompt_ids),
            output_ids=output_ids,
            text=text,
            elapsed_sec=elapsed_sec,
            ttft_sec=ttft_sec,
            target_forward_passes=target_passes,
            draft_forward_passes=draft_passes,
            total_drafted_tokens=total_drafted,
            total_accepted_tokens=total_accepted,
            all_accepted_steps=all_accepted_steps,
            total_steps=len(traces),
            traces=traces,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        k: int = 5,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        seed: int | None = None,
    ) -> GenerationOutput:
        """Run complete speculative decoding generation and return final metrics."""
        final_output: GenerationOutput | None = None
        for item in self.generate_stream(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            k=k,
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
