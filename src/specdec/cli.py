"""Command-line runner for comparing Vanilla vs. Speculative Decoding."""

from __future__ import annotations

import argparse
from transformers import AutoModelForCausalLM

from .baseline import VanillaDecoder
from .drafters import PromptLookupDrafter, SmallModelDrafter
from .speculative import SpeculativeDecoder
from .static_runner import StaticModelStepper
from .utils import format_chat_prompt, load_model_and_tokenizer, resolve_device, resolve_dtype


def main() -> None:
    parser = argparse.ArgumentParser(description="Speculative Decoding CLI Runner")
    parser.add_argument("--target", required=True, help="Target model path or HuggingFace ID")
    parser.add_argument("--draft", default=None, help="Draft model path/ID (omit when using --drafter lookup)")
    parser.add_argument(
        "--drafter",
        choices=["small_lm", "lookup"],
        default="small_lm",
        help="Drafting strategy: small_lm or N-gram prompt lookup",
    )
    parser.add_argument("--prompt", default="Explain why speculative decoding speeds up LLM inference without losing quality.", help="Input user prompt")
    parser.add_argument("--k", type=int, default=5, help="Speculative draft length K")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling filter")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, cuda:0, mps, cpu")
    parser.add_argument("--dtype", default="auto", help="Dtype: auto, bfloat16, float16, float32")
    parser.add_argument("--raw-prompt", action="store_true", help="Do not wrap prompt in chat template")
    parser.add_argument("--warmup", action="store_true", help="Run a short warmup pass before timing")
    parser.add_argument("--compile", action="store_true", help="Enable O(1)-rollback StaticCache + CUDA Graph compilation on CUDA")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    dt = resolve_dtype(args.dtype, dev)
    use_compile = bool(args.compile and dev.type == "cuda")
    print(f"[Init] Device={dev} | Dtype={dt} | CompiledStaticCache={use_compile}")

    target_model, tokenizer, dev = load_model_and_tokenizer(args.target, device=dev, dtype=dt)

    if args.drafter == "small_lm":
        if not args.draft:
            raise ValueError("--draft model path/ID is required when --drafter=small_lm")
        draft_model = AutoModelForCausalLM.from_pretrained(
            args.draft,
            torch_dtype=dt,
            trust_remote_code=True,
        ).to(dev).eval()
        drafter = SmallModelDrafter(
            draft_model=draft_model,
            device=dev,
            use_static_cache=use_compile,
            compile_model=use_compile,
        )
    else:
        drafter = PromptLookupDrafter(max_ngram=4, min_ngram=2)

    formatted = args.prompt if args.raw_prompt else format_chat_prompt(tokenizer, args.prompt, enable_thinking=False)
    prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)

    shared_stepper = (
        StaticModelStepper(
            target_model,
            device=dev,
            max_cache_len=max(2048, len(prompt_ids) + args.max_new_tokens + 32),
            enable_compile=True,
            compile_shapes=(1, args.k + 1),
        )
        if use_compile
        else None
    )
    vanilla = VanillaDecoder(
        target_model=target_model,
        tokenizer=tokenizer,
        device=dev,
        stepper=shared_stepper,
        compile_model=use_compile,
    )
    spec = SpeculativeDecoder(
        target_model=target_model,
        drafter=drafter,
        tokenizer=tokenizer,
        device=dev,
        stepper=shared_stepper,
        compile_model=use_compile,
        compile_k_values=(args.k,),
    )

    if args.warmup or use_compile:
        for _ in range(2 if use_compile else 1):
            _ = vanilla.generate(prompt_ids[:16], max_new_tokens=max(12, args.k + 2), temperature=0.0, stop_on_eos=False)
            _ = spec.generate(prompt_ids[:16], max_new_tokens=max(12, args.k + 2), k=args.k, temperature=0.0, stop_on_eos=False)

    out_v = vanilla.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    out_s = spec.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        k=args.k,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )

    speedup = out_s.tokens_per_sec / max(out_v.tokens_per_sec, 1e-9)
    exact_match = out_v.output_ids == out_s.output_ids

    print("\n================ RESULTS ================")
    print(f"Prompt tokens         : {len(prompt_ids)}")
    print(f"Vanilla               : {out_v.num_generated_tokens} tok in {out_v.elapsed_sec:.3f}s ({out_v.tokens_per_sec:.2f} tok/s, {out_v.target_forward_passes} target passes)")
    print(f"Speculative (K={args.k}, {args.drafter}): {out_s.num_generated_tokens} tok in {out_s.elapsed_sec:.3f}s ({out_s.tokens_per_sec:.2f} tok/s, {out_s.target_forward_passes} target passes)")
    print(f"Speedup               : {speedup:.2f}x")
    print(f"Acceptance rate       : {out_s.acceptance_rate:.1%} ({out_s.total_accepted_tokens}/{out_s.total_drafted_tokens}), {out_s.tokens_per_target_pass:.2f} tok/target-pass")
    if args.temperature <= 0.0:
        print(f"Greedy exact match    : {exact_match}")
    print("-----------------------------------------")
    print(out_s.text)


if __name__ == "__main__":
    main()
