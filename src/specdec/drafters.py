"""Speculative token drafters: Small-LM KV-cache drafter and N-gram Prompt Lookup drafter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch

from .kv_cache import create_kv_cache, crop_kv_cache, get_cache_seq_length
from .static_runner import StaticModelStepper
from .utils import logits_to_probs, sample_token_tensor


@dataclass
class DraftProposal:
    """Proposed speculative tokens and (optional) draft distributions for verification."""

    token_ids: list[int]
    probs: torch.Tensor | None = None  # [m, V_draft] in float32 when temperature > 0 and not point-mass
    is_point_mass: bool = False  # True for deterministic drafters (e.g., Prompt Lookup)
    forward_passes: int = 0


class BaseDrafter(ABC):
    """Abstract interface for speculative token drafting modules."""

    name: str = "drafter"

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal state / KV-cache before a new prompt."""

    @abstractmethod
    def propose(
        self,
        committed_ids: list[int],
        k: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_ids: set[int] | None = None,
        stop_on_eos: bool = True,
        target_vocab_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> DraftProposal:
        """Propose up to `k` candidate continuation tokens following `committed_ids`."""

    @abstractmethod
    def rollback_to(self, prefix_len: int) -> None:
        """Synchronize internal KV-cache to keep at most `prefix_len` prefix tokens."""


class SmallModelDrafter(BaseDrafter):
    """K-step autoregressive drafter backed by a smaller causal LM with incremental KV-cache."""

    name: str = "small_lm"

    def __init__(
        self,
        draft_model: Any,
        device: torch.device | None = None,
        use_static_cache: bool = False,
        compile_model: bool = False,
        max_cache_len: int = 2048,
        stepper: Any | None = None,
    ) -> None:
        self.draft_model = draft_model
        self.device = device or next(draft_model.parameters()).device
        if stepper is not None:
            # Accept an externally constructed stepper (e.g. StaticModelStepper on CUDA or
            # NpuGraphStepper on Ascend) so target and drafter can be built symmetrically.
            self.stepper = stepper
            self.cache = None
        elif use_static_cache or compile_model:
            self.stepper: StaticModelStepper | None = StaticModelStepper(
                model=draft_model,
                device=self.device,
                max_cache_len=max_cache_len,
                enable_compile=compile_model,
                compile_shapes=(1,),
            )
            self.cache = None
        else:
            self.stepper = None
            self.cache = create_kv_cache()

    def reset(self) -> None:
        if self.stepper is not None:
            self.stepper.reset()
        else:
            self.cache = create_kv_cache()

    @torch.inference_mode()
    def propose(
        self,
        committed_ids: list[int],
        k: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_ids: set[int] | None = None,
        stop_on_eos: bool = True,
        target_vocab_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> DraftProposal:
        if k <= 0:
            return DraftProposal(token_ids=[], probs=None, is_point_mass=False, forward_passes=0)

        cache_len = self.stepper.cache_len if self.stepper is not None else get_cache_seq_length(self.cache)
        unfed_ids = committed_ids[cache_len:]
        if not unfed_ids:
            raise RuntimeError(
                f"Draft KV-cache length ({cache_len}) unexpectedly >= committed length ({len(committed_ids)})."
            )

        draft_tok_tensors: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []
        passes = 0

        draft_vocab_size: int | None = getattr(
            getattr(self.draft_model, "config", None), "vocab_size", None
        )
        if draft_vocab_size is not None:
            safe_unfed = [tok if 0 <= tok < draft_vocab_size else 0 for tok in unfed_ids]
        else:
            safe_unfed = unfed_ids

        # When compiled 1-token CUDA Graph is active and len(safe_unfed) == 2 (all-accepted bonus step),
        # advance the first token via the 1-token CUDA Graph (~0.5ms) instead of falling back to eager (15ms).
        if self.stepper is not None and 1 in self.stepper._compiled_fns and len(safe_unfed) == 2:
            first_tok = torch.tensor([[safe_unfed[0]]], dtype=torch.long, device=self.device)
            _ = self.stepper.forward(first_tok)
            passes += 1
            step_input = torch.tensor([[safe_unfed[1]]], dtype=torch.long, device=self.device)
        else:
            step_input = torch.tensor([safe_unfed], dtype=torch.long, device=self.device)

        # Queue all K draft forward passes asynchronously on device without per-step .item() CPU stalls.
        for _ in range(k):
            if self.stepper is not None:
                logits_2d = self.stepper.forward(step_input)
                last_logits = logits_2d[-1, :]
            else:
                outputs = self.draft_model(
                    input_ids=step_input,
                    past_key_values=self.cache,
                    use_cache=True,
                )
                self.cache = outputs.past_key_values
                last_logits = outputs.logits[0, -1, :]
            passes += 1
            if target_vocab_size is not None and last_logits.shape[-1] > target_vocab_size:
                last_logits = last_logits[:target_vocab_size]

            if temperature <= 0.0:
                next_tok = torch.argmax(last_logits, dim=-1).to(dtype=torch.long).view(1, 1)
            else:
                probs = logits_to_probs(last_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                next_tok = sample_token_tensor(probs, generator=generator)
                draft_probs_list.append(probs)

            draft_tok_tensors.append(next_tok)
            if draft_vocab_size is not None and (target_vocab_size is None or target_vocab_size > draft_vocab_size):
                step_input = next_tok.clamp(min=0, max=draft_vocab_size - 1)
            else:
                step_input = next_tok

        # Single device-to-host transfer for all K drafted token IDs at once.
        raw_tokens: list[int] = torch.cat(draft_tok_tensors, dim=-1)[0].tolist()
        draft_tokens = raw_tokens
        if stop_on_eos and eos_token_ids:
            for idx, tok_id in enumerate(raw_tokens):
                if tok_id in eos_token_ids:
                    draft_tokens = raw_tokens[: idx + 1]
                    if draft_probs_list:
                        draft_probs_list = draft_probs_list[: idx + 1]
                    break

        stacked_probs = torch.stack(draft_probs_list, dim=0) if draft_probs_list else None
        return DraftProposal(
            token_ids=draft_tokens,
            probs=stacked_probs,
            is_point_mass=False,
            forward_passes=passes,
        )

    def rollback_to(self, prefix_len: int) -> None:
        if self.stepper is not None:
            self.stepper.rollback_to(prefix_len)
            return
        current = get_cache_seq_length(self.cache)
        if current > prefix_len:
            self.cache = crop_kv_cache(self.cache, prefix_len)


class PromptLookupDrafter(BaseDrafter):
    """Zero-parameter N-gram Prompt Lookup drafter (Saxena, 2023).

    Searches the prompt and already-generated prefix from right-to-left for the longest
    matching trailing n-gram (`max_ngram` down to `min_ngram`) and proposes up to `k`
    subsequent tokens as a deterministic point-mass proposal.
    """

    name: str = "prompt_lookup"

    def __init__(self, max_ngram: int = 4, min_ngram: int = 2) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(f"Invalid ngram bounds: min_ngram={min_ngram}, max_ngram={max_ngram}")
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

    def reset(self) -> None:
        pass

    def propose(
        self,
        committed_ids: list[int],
        k: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_ids: set[int] | None = None,
        stop_on_eos: bool = True,
        target_vocab_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> DraftProposal:
        if k <= 0 or len(committed_ids) <= self.min_ngram:
            return DraftProposal(token_ids=[], probs=None, is_point_mass=True, forward_passes=0)

        seq_len = len(committed_ids)
        upper_n = min(self.max_ngram, seq_len - 1)

        for n in range(upper_n, self.min_ngram - 1, -1):
            pattern = committed_ids[seq_len - n :]
            first_tok = pattern[0]
            # Search right-to-left so the most recent matching context takes precedence.
            # Latest possible match start index with at least 1 continuation token is seq_len - n - 1.
            for idx in range(seq_len - n - 1, -1, -1):
                if committed_ids[idx] == first_tok and committed_ids[idx : idx + n] == pattern:
                    cont_start = idx + n
                    cont_end = min(cont_start + k, seq_len)
                    cand = list(committed_ids[cont_start:cont_end])
                    if stop_on_eos and eos_token_ids:
                        clipped: list[int] = []
                        for tok in cand:
                            clipped.append(tok)
                            if tok in eos_token_ids:
                                break
                        cand = clipped
                    if cand:
                        return DraftProposal(
                            token_ids=cand,
                            probs=None,
                            is_point_mass=True,
                            forward_passes=0,
                        )

        return DraftProposal(token_ids=[], probs=None, is_point_mass=True, forward_passes=0)

    def rollback_to(self, prefix_len: int) -> None:
        pass
