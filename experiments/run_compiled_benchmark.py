#!/usr/bin/env python3
"""Apples-to-apples StaticCache + CUDA Graph compiled benchmark on NVIDIA L20X.

Eliminates Python per-layer dispatch & DynamicCache `torch.cat` overhead symmetrically across BOTH
Vanilla Baseline and Speculative Decoding to expose true HBM3e memory-bandwidth-bound speedups.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.run_suite import (  # noqa: E402
    _record_from_output,
    common_prefix_ratio,
    compute_target_nll,
    summarize_records,
)
from specdec import (  # noqa: E402
    GenerationOutput,
    PromptLookupDrafter,
    SmallModelDrafter,
    SpeculativeDecoder,
    StaticModelStepper,
    VanillaDecoder,
    format_chat_prompt,
    load_model_and_tokenizer,
    resolve_device,
    resolve_dtype,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run compiled StaticCache + CUDA Graph speculative benchmark.")
    parser.add_argument("--ckpt-root", type=Path, default=Path("/cpfs01/cuidi/ckpts/specdec"))
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "eval_prompts.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-cache-len", type=int, default=1536)
    parser.add_argument("--ablation-prompts-per-domain", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    dt = resolve_dtype("bfloat16", dev)

    prompts_all: list[dict[str, str]] = json.loads(args.prompts.read_text(encoding="utf-8"))
    ablation_subset: list[dict[str, str]] = []
    for dom in ("writing", "code", "summarization"):
        ablation_subset.extend([p for p in prompts_all if p["domain"] == dom][: args.ablation_prompts_per_domain])

    results: dict[str, Any] = {
        "qwen3_8b_compiled_greedy": {},
        "qwen3_8b_compiled_sampling_t07": {},
        "qwen3_8b_compiled_ablation_k": {},
        "qwen25_7b_compiled_greedy": {},
    }

    # 1. Qwen3-8B Compiled Suite
    print("=== [Compiled 1] Loading Qwen3-8B + Qwen3-0.6B + Qwen3-1.7B with StaticCache + CUDA Graphs ===", flush=True)
    q3_target, q3_tok, _ = load_model_and_tokenizer(str(args.ckpt_root / "Qwen3-8B"), device=dev, dtype=dt)
    q3_d06 = AutoModelForCausalLM.from_pretrained(str(args.ckpt_root / "Qwen3-0.6B"), torch_dtype=dt).to(dev).eval()
    q3_d17 = AutoModelForCausalLM.from_pretrained(str(args.ckpt_root / "Qwen3-1.7B"), torch_dtype=dt).to(dev).eval()

    encoded_q3 = {
        item["id"]: q3_tok.encode(format_chat_prompt(q3_tok, item["prompt"], enable_thinking=False), add_special_tokens=False)
        for item in prompts_all
    }

    k_sweep_vals = [1, 2, 3, 4, 5, 6, 8]
    target_stepper = StaticModelStepper(
        q3_target,
        device=dev,
        max_cache_len=args.max_cache_len,
        enable_compile=True,
        compile_shapes=(1, *(kv + 1 for kv in k_sweep_vals)),
    )
    vanilla_q3 = VanillaDecoder(q3_target, q3_tok, device=dev, stepper=target_stepper, compile_model=True)
    drafter_06b = SmallModelDrafter(q3_d06, device=dev, use_static_cache=True, compile_model=True, max_cache_len=args.max_cache_len)
    drafter_17b = SmallModelDrafter(q3_d17, device=dev, use_static_cache=True, compile_model=True, max_cache_len=args.max_cache_len)
    drafter_lu = PromptLookupDrafter(max_ngram=4, min_ngram=2)

    spec_06b = SpeculativeDecoder(q3_target, drafter_06b, q3_tok, device=dev, stepper=target_stepper, compile_model=True)
    spec_17b = SpeculativeDecoder(q3_target, drafter_17b, q3_tok, device=dev, stepper=target_stepper, compile_model=True)
    spec_lu = SpeculativeDecoder(q3_target, drafter_lu, q3_tok, device=dev, stepper=target_stepper, compile_model=True)

    # Warmup all CUDA Graph shapes (compile overhead occurs strictly here, excluded from benchmark!)
    print("  Warming up & capturing fixed-shape CUDA Graphs...", flush=True)
    warm_ids = encoded_q3[prompts_all[0]["id"]][:32]
    for _ in range(2):
        _ = vanilla_q3.generate(warm_ids, max_new_tokens=16, temperature=0.0, stop_on_eos=False)
        for kv in k_sweep_vals:
            _ = spec_06b.generate(warm_ids, max_new_tokens=max(16, kv + 4), k=kv, temperature=0.0, stop_on_eos=False)
            _ = spec_17b.generate(warm_ids, max_new_tokens=max(16, kv + 4), k=kv, temperature=0.0, stop_on_eos=False)
    print("  CUDA Graphs captured & warmed up!", flush=True)

    # 1a. Full 30-prompt Greedy (K=5)
    v_outs: dict[str, GenerationOutput] = {}
    v_tps: dict[str, float] = {}
    v_recs: list[dict[str, Any]] = []
    for item in prompts_all:
        p_ids = encoded_q3[item["id"]]
        out = vanilla_q3.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.0)
        nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
        v_outs[item["id"]] = out
        v_tps[item["id"]] = out.tokens_per_sec
        v_recs.append(_record_from_output(item, out, nll))
    results["qwen3_8b_compiled_greedy"]["vanilla"] = summarize_records(v_recs)
    print("  Compiled Vanilla Qwen3-8B:", results["qwen3_8b_compiled_greedy"]["vanilla"]["overall"], flush=True)

    for name, dec in [("prompt_lookup_k5", spec_lu), ("qwen3_0.6b_k5", spec_06b), ("qwen3_1.7b_k5", spec_17b)]:
        recs = []
        for item in prompts_all:
            p_ids = encoded_q3[item["id"]]
            out = dec.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.0)
            nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
            recs.append(_record_from_output(item, out, nll, ref_out=v_outs[item["id"]]))
        results["qwen3_8b_compiled_greedy"][name] = summarize_records(recs, baseline_tps_by_id=v_tps)
        print(f"  Compiled {name}:", results["qwen3_8b_compiled_greedy"][name]["overall"], flush=True)

    # 1b. Full 30-prompt Sampling (T=0.7, top_p=0.9, K=5)
    vs_outs: dict[str, GenerationOutput] = {}
    vs_tps: dict[str, float] = {}
    vs_recs: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts_all):
        p_ids = encoded_q3[item["id"]]
        out = vanilla_q3.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.7, top_p=0.9, seed=1000 + idx)
        nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
        vs_outs[item["id"]] = out
        vs_tps[item["id"]] = out.tokens_per_sec
        vs_recs.append(_record_from_output(item, out, nll))
    results["qwen3_8b_compiled_sampling_t07"]["vanilla"] = summarize_records(vs_recs)
    print("  Compiled Vanilla (T=0.7):", results["qwen3_8b_compiled_sampling_t07"]["vanilla"]["overall"], flush=True)

    for name, dec in [("prompt_lookup_k5", spec_lu), ("qwen3_0.6b_k5", spec_06b), ("qwen3_1.7b_k5", spec_17b)]:
        recs = []
        for idx, item in enumerate(prompts_all):
            p_ids = encoded_q3[item["id"]]
            out = dec.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.7, top_p=0.9, seed=2000 + idx)
            nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
            rec = _record_from_output(item, out, nll)
            rec["baseline_elapsed_sec"] = vs_outs[item["id"]].elapsed_sec
            rec["baseline_num_tokens"] = vs_outs[item["id"]].num_generated_tokens
            recs.append(rec)
        results["qwen3_8b_compiled_sampling_t07"][name] = summarize_records(recs, baseline_tps_by_id=vs_tps)
        print(f"  Compiled {name} (T=0.7):", results["qwen3_8b_compiled_sampling_t07"][name]["overall"], flush=True)

    # 1c. Compiled K-sweep on 12-prompt balanced subset
    sub_base_outs = {p["id"]: v_outs[p["id"]] for p in ablation_subset}
    sub_base_tps = {p["id"]: v_tps[p["id"]] for p in ablation_subset}
    sweeps: dict[str, list[dict[str, Any]]] = {"qwen3_0.6b": [], "qwen3_1.7b": [], "prompt_lookup": []}
    for kv in k_sweep_vals:
        for skey, dec in [("qwen3_0.6b", spec_06b), ("qwen3_1.7b", spec_17b), ("prompt_lookup", spec_lu)]:
            recs = []
            for item in ablation_subset:
                p_ids = encoded_q3[item["id"]]
                out = dec.generate(p_ids, max_new_tokens=args.max_new_tokens, k=kv, temperature=0.0)
                recs.append(_record_from_output(item, out, 0.0, ref_out=sub_base_outs[item["id"]]))
            s = summarize_records(recs, baseline_tps_by_id=sub_base_tps)["overall"]
            s["k"] = kv
            sweeps[skey].append(s)
            print(f"  Compiled K={kv} | {skey}: {s['aggregate_tokens_per_sec']} tok/s ({s['speedup_vs_vanilla']}x)", flush=True)
    results["qwen3_8b_compiled_ablation_k"] = {
        "vanilla_baseline": summarize_records([r for r in v_recs if r["id"] in sub_base_outs])["overall"],
        "sweeps": sweeps,
    }

    # 1d. Compiled Temperature sweep on 12-prompt balanced subset
    temps = [0.0, 0.3, 0.7, 1.0, 1.3]
    temp_sweeps: dict[str, list[dict[str, Any]]] = {"qwen3_0.6b_k5": [], "qwen3_1.7b_k5": []}
    for temp in temps:
        tb_outs: dict[str, GenerationOutput] = {}
        tb_tps: dict[str, float] = {}
        for idx, item in enumerate(ablation_subset):
            p_ids = encoded_q3[item["id"]]
            bo = vanilla_q3.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=temp, seed=4000 + idx)
            tb_outs[item["id"]] = bo
            tb_tps[item["id"]] = bo.tokens_per_sec
        for tkey, dec in [("qwen3_0.6b_k5", spec_06b), ("qwen3_1.7b_k5", spec_17b)]:
            recs = []
            for idx, item in enumerate(ablation_subset):
                p_ids = encoded_q3[item["id"]]
                out = dec.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=temp, seed=5000 + idx)
                nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
                rec = _record_from_output(item, out, nll, ref_out=tb_outs[item["id"]] if temp == 0.0 else None)
                rec["baseline_elapsed_sec"] = tb_outs[item["id"]].elapsed_sec
                rec["baseline_num_tokens"] = tb_outs[item["id"]].num_generated_tokens
                recs.append(rec)
            s = summarize_records(recs, baseline_tps_by_id=tb_tps)["overall"]
            s["temperature"] = temp
            temp_sweeps[tkey].append(s)
            print(f"  Compiled T={temp} | {tkey}: {s['aggregate_tokens_per_sec']} tok/s ({s['speedup_vs_vanilla']}x)", flush=True)
    results["qwen3_8b_compiled_ablation_temp"] = temp_sweeps

    del vanilla_q3, spec_06b, spec_17b, spec_lu, drafter_06b, drafter_17b, target_stepper, q3_target, q3_d06, q3_d17
    torch._dynamo.reset()
    _free_gpu()

    # 2. Qwen2.5-7B-Instruct Compiled Generality Suite
    print("\n=== [Compiled 2] Loading Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct with StaticCache + CUDA Graphs ===", flush=True)
    q25_target, q25_tok, _ = load_model_and_tokenizer(str(args.ckpt_root / "Qwen2.5-7B-Instruct"), device=dev, dtype=dt)
    q25_draft = AutoModelForCausalLM.from_pretrained(str(args.ckpt_root / "Qwen2.5-0.5B-Instruct"), torch_dtype=dt).to(dev).eval()

    encoded_q25 = {
        item["id"]: q25_tok.encode(format_chat_prompt(q25_tok, item["prompt"], enable_thinking=False), add_special_tokens=False)
        for item in prompts_all
    }

    q25_stepper = StaticModelStepper(
        q25_target,
        device=dev,
        max_cache_len=args.max_cache_len,
        enable_compile=True,
        compile_shapes=(1, 6),
    )
    v_q25 = VanillaDecoder(q25_target, q25_tok, device=dev, stepper=q25_stepper, compile_model=True)
    d_q25 = SmallModelDrafter(q25_draft, device=dev, use_static_cache=True, compile_model=True, max_cache_len=args.max_cache_len)
    s_q25_lm = SpeculativeDecoder(q25_target, d_q25, q25_tok, device=dev, stepper=q25_stepper, compile_model=True)
    s_q25_lu = SpeculativeDecoder(q25_target, PromptLookupDrafter(4, 2), q25_tok, device=dev, stepper=q25_stepper, compile_model=True)

    warm25 = encoded_q25[prompts_all[0]["id"]][:32]
    for _ in range(2):
        _ = v_q25.generate(warm25, max_new_tokens=16, temperature=0.0, stop_on_eos=False)
        _ = s_q25_lm.generate(warm25, max_new_tokens=16, k=5, temperature=0.0, stop_on_eos=False)

    q25_v_outs: dict[str, GenerationOutput] = {}
    q25_v_tps: dict[str, float] = {}
    q25_v_recs: list[dict[str, Any]] = []
    for item in prompts_all:
        p_ids = encoded_q25[item["id"]]
        out = v_q25.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.0)
        nll = compute_target_nll(q25_target, p_ids, out.output_ids, dev)
        q25_v_outs[item["id"]] = out
        q25_v_tps[item["id"]] = out.tokens_per_sec
        q25_v_recs.append(_record_from_output(item, out, nll))
    results["qwen25_7b_compiled_greedy"]["vanilla"] = summarize_records(q25_v_recs)
    print("  Compiled Vanilla Qwen2.5-7B:", results["qwen25_7b_compiled_greedy"]["vanilla"]["overall"], flush=True)

    for name, dec in [("prompt_lookup_k5", s_q25_lu), ("qwen25_0.5b_k5", s_q25_lm)]:
        recs = []
        for item in prompts_all:
            p_ids = encoded_q25[item["id"]]
            out = dec.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.0)
            nll = compute_target_nll(q25_target, p_ids, out.output_ids, dev)
            recs.append(_record_from_output(item, out, nll, ref_out=q25_v_outs[item["id"]]))
        results["qwen25_7b_compiled_greedy"][name] = summarize_records(recs, baseline_tps_by_id=q25_v_tps)
        print(f"  Compiled {name}:", results["qwen25_7b_compiled_greedy"][name]["overall"], flush=True)

    out_path = args.output_dir / "compiled_cuda_graph_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved compiled CUDA Graph benchmark results to {out_path}", flush=True)

    del v_q25, s_q25_lm, s_q25_lu, d_q25, q25_stepper, q25_target, q25_draft
    torch._dynamo.reset()
    _free_gpu()

    # 3. Strict FP32 Exact Bit-Level Greedy Audit (eliminating BF16 GEMV vs GEMM 1-ULP rounding)
    print("\n=== [Stage 3] Strict FP32 Exact Greedy Token-by-Token Audit (Qwen3-1.7B -> Qwen3-0.6B, 12 prompts) ===", flush=True)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    fp32_target, fp32_tok, _ = load_model_and_tokenizer(
        str(args.ckpt_root / "Qwen3-1.7B"), device=dev, dtype=torch.float32
    )
    fp32_draft = AutoModelForCausalLM.from_pretrained(
        str(args.ckpt_root / "Qwen3-0.6B"), torch_dtype=torch.float32
    ).to(dev).eval()
    fp32_vanilla = VanillaDecoder(fp32_target, fp32_tok, device=dev, use_static_cache=True, max_cache_len=args.max_cache_len)
    fp32_spec_lm = SpeculativeDecoder(
        fp32_target,
        SmallModelDrafter(fp32_draft, device=dev, use_static_cache=True, max_cache_len=args.max_cache_len),
        fp32_tok,
        device=dev,
        use_static_cache=True,
        max_cache_len=args.max_cache_len,
    )
    fp32_spec_lu = SpeculativeDecoder(
        fp32_target,
        PromptLookupDrafter(max_ngram=4, min_ngram=2),
        fp32_tok,
        device=dev,
        use_static_cache=True,
        max_cache_len=args.max_cache_len,
    )

    fp32_audit: list[dict[str, Any]] = []
    for item in ablation_subset:
        p_ids = encoded_q3[item["id"]]
        ref = fp32_vanilla.generate(p_ids, max_new_tokens=96, temperature=0.0)
        s_lm = fp32_spec_lm.generate(p_ids, max_new_tokens=96, k=5, temperature=0.0)
        s_lu = fp32_spec_lu.generate(p_ids, max_new_tokens=96, k=5, temperature=0.0)
        fp32_audit.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "tokens": ref.num_generated_tokens,
                "small_lm_exact_match": s_lm.output_ids == ref.output_ids,
                "small_lm_prefix_match": common_prefix_ratio(s_lm.output_ids, ref.output_ids),
                "lookup_exact_match": s_lu.output_ids == ref.output_ids,
                "lookup_prefix_match": common_prefix_ratio(s_lu.output_ids, ref.output_ids),
            }
        )

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    audit_summary = {
        "num_prompts": len(fp32_audit),
        "max_new_tokens": 96,
        "small_lm_exact_match_rate": sum(1 for r in fp32_audit if r["small_lm_exact_match"]) / len(fp32_audit),
        "lookup_exact_match_rate": sum(1 for r in fp32_audit if r["lookup_exact_match"]) / len(fp32_audit),
        "records": fp32_audit,
    }
    (args.output_dir / "fp32_greedy_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print("[Stage 3 Done] FP32 Exact Match:", audit_summary["small_lm_exact_match_rate"], audit_summary["lookup_exact_match_rate"], flush=True)


if __name__ == "__main__":
    main()
