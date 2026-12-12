"""Device management, probability distributions, and model loading helpers."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA, Ascend NPU, Apple MPS, or CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "npu") and torch.npu.is_available():  # type: ignore[attr-defined]
        return torch.device("npu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype: str = "auto", device: torch.device | None = None) -> torch.dtype:
    """Resolve string dtype ('auto', 'bfloat16', 'float16', 'float32') to torch.dtype."""
    if dtype == "float32" or dtype == "fp32":
        return torch.float32
    if dtype == "float16" or dtype == "fp16":
        return torch.float16
    if dtype == "bfloat16" or dtype == "bf16":
        return torch.bfloat16
    if device is not None and device.type == "cpu":
        return torch.float32
    if device is not None and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerator queues for accurate latency benchmarking."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()  # type: ignore[attr-defined]


def extract_eos_token_ids(tokenizer: Any, model: Any = None) -> set[int]:
    """Collect all valid EOS token IDs from tokenizer and model generation_config."""
    eos_ids: set[int] = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos_ids.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in tok_eos)

    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in cfg_eos)
    return eos_ids


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert raw logits [..., V] into normalized float32 probabilities.

    When temperature <= 0, returns a deterministic one-hot distribution on argmax.
    """
    logits_f32 = logits.to(torch.float32)
    if temperature <= 0.0:
        argmax_idx = torch.argmax(logits_f32, dim=-1, keepdim=True)
        probs = torch.zeros_like(logits_f32)
        probs.scatter_(-1, argmax_idx, 1.0)
        return probs

    scaled = logits_f32 / float(temperature)

    if top_k > 0 and top_k < scaled.shape[-1]:
        topk_vals, _ = torch.topk(scaled, top_k, dim=-1)
        threshold = topk_vals[..., -1:]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cumulative_probs > float(top_p)
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove_mask = torch.zeros_like(sorted_remove)
        remove_mask.scatter_(-1, sorted_indices, sorted_remove)
        scaled = scaled.masked_fill(remove_mask, float("-inf"))

    return torch.softmax(scaled, dim=-1)


def make_rng(device: torch.device, seed: int | None) -> torch.Generator | None:
    """Create a seeded torch.Generator directly on CUDA/CPU device to avoid D2H probability copies."""
    if seed is None:
        return None
    gen_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    gen = torch.Generator(device=gen_dev)
    gen.manual_seed(int(seed))
    return gen


def sample_token_tensor(
    probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw a [1, 1] token ID tensor on `probs.device` without forcing a CPU synchronization when possible."""
    if generator is not None and generator.device != probs.device:
        probs_cpu = probs.detach().to("cpu", dtype=torch.float32)
        sampled_cpu = torch.multinomial(probs_cpu, num_samples=1, generator=generator)
        return sampled_cpu.to(device=probs.device, dtype=torch.long).view(1, 1)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return sampled.to(dtype=torch.long).view(1, 1)


def sample_from_probs(
    probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> int:
    """Draw a single Python int token ID from a 1D probability vector [V]."""
    return int(sample_token_tensor(probs, generator=generator).item())


def residual_probs(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute normalized residual distribution norm(max(0, p - q)) for lossless rejection sampling."""
    diff = torch.clamp(target_probs - draft_probs, min=0.0)
    total = diff.sum(dim=-1, keepdim=True)
    if float(total.item()) <= eps:
        return target_probs
    return diff / total


def point_mass_residual_probs(
    target_probs: torch.Tensor,
    rejected_token_id: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute norm(max(0, p - e_d)) in O(V) without allocating a one-hot draft vector.

    For deterministic proposals q = e_d (e.g. Prompt Lookup), max(0, p(x) - q(x)) equals
    0 for x == d and p(x) for x != d, normalized by (1 - p(d)).
    """
    diff = target_probs.clone()
    diff[rejected_token_id] = 0.0
    total = diff.sum()
    if float(total.item()) <= eps:
        return target_probs
    return diff / total


def format_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Format prompt via tokenizer chat template, explicitly controlling Qwen3 thinking mode."""
    if not hasattr(tokenizer, "apply_chat_template") or getattr(tokenizer, "chat_template", None) is None:
        return user_prompt

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if "enable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["enable_thinking"] = enable_thinking
    except (TypeError, ValueError):
        pass

    try:
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return str(tokenizer.apply_chat_template(messages, **kwargs))


def load_model_and_tokenizer(
    model_name_or_path: str,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "auto",
) -> tuple[Any, Any, torch.device]:
    """Load causal LM and tokenizer onto target device in eval mode."""
    resolved_dev = resolve_device(device) if isinstance(device, str) else device
    resolved_dt = resolve_dtype(dtype, resolved_dev) if isinstance(dtype, str) else dtype

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=resolved_dt,
        trust_remote_code=True,
    )
    model.to(resolved_dev)
    model.eval()
    return model, tokenizer, resolved_dev
