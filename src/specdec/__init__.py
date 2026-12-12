"""From-scratch lossless Speculative Decoding engine for autoregressive LLMs."""

from .baseline import VanillaDecoder
from .drafters import BaseDrafter, DraftProposal, PromptLookupDrafter, SmallModelDrafter
from .kv_cache import create_kv_cache, crop_kv_cache, get_cache_seq_length
from .speculative import SpeculativeDecoder
from .static_runner import StaticModelStepper
from .types import GenerationOutput, StepTrace
from .utils import (
    extract_eos_token_ids,
    format_chat_prompt,
    load_model_and_tokenizer,
    logits_to_probs,
    point_mass_residual_probs,
    residual_probs,
    resolve_device,
    resolve_dtype,
    sample_from_probs,
    synchronize_device,
)

__all__ = [
    "BaseDrafter",
    "DraftProposal",
    "GenerationOutput",
    "PromptLookupDrafter",
    "SmallModelDrafter",
    "SpeculativeDecoder",
    "StaticModelStepper",
    "StepTrace",
    "VanillaDecoder",
    "create_kv_cache",
    "crop_kv_cache",
    "extract_eos_token_ids",
    "format_chat_prompt",
    "get_cache_seq_length",
    "load_model_and_tokenizer",
    "logits_to_probs",
    "point_mass_residual_probs",
    "residual_probs",
    "resolve_device",
    "resolve_dtype",
    "sample_from_probs",
    "synchronize_device",
]
