"""Data structures for speculative decoding outputs and step traces."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StepTrace:
    """Per-verification-step trace for diagnostics and live UI visualization."""

    step_idx: int
    draft_tokens: list[int]
    accepted_tokens: list[int]
    final_token: int
    all_drafts_accepted: bool
    step_latency_sec: float = 0.0

    @property
    def emitted_tokens(self) -> list[int]:
        return [*self.accepted_tokens, self.final_token]


@dataclass
class GenerationOutput:
    """Complete output and performance statistics for a single generation run."""

    method: str
    prompt_ids: list[int]
    output_ids: list[int]
    text: str
    elapsed_sec: float
    ttft_sec: float
    target_forward_passes: int
    draft_forward_passes: int
    total_drafted_tokens: int = 0
    total_accepted_tokens: int = 0
    all_accepted_steps: int = 0
    total_steps: int = 0
    traces: list[StepTrace] = field(default_factory=list)

    @property
    def num_generated_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def tokens_per_sec(self) -> float:
        if self.elapsed_sec <= 0.0:
            return 0.0
        return self.num_generated_tokens / self.elapsed_sec

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted_tokens <= 0:
            return 0.0
        return self.total_accepted_tokens / self.total_drafted_tokens

    @property
    def all_accepted_fraction(self) -> float:
        if self.total_steps <= 0:
            return 0.0
        return self.all_accepted_steps / self.total_steps

    @property
    def tokens_per_target_pass(self) -> float:
        if self.target_forward_passes <= 0:
            return 0.0
        return self.num_generated_tokens / self.target_forward_passes
