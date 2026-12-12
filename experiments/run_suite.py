#!/usr/bin/env python3
"""Comprehensive GPU benchmark, lossless audit, and ablation suite for Speculative Decoding."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec import (  # noqa: E402
    GenerationOutput,
    PromptLookupDrafter,
    SmallModelDrafter,
    SpeculativeDecoder,
    VanillaDecoder,
    format_chat_prompt,
    get_cache_seq_length,
    load_model_and_tokenizer,
    resolve_device,
    resolve_dtype,
    sample_from_probs,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def compute_target_nll(
    target_model: Any,
    prompt_ids: list[int],
    output_ids: list[int],
    device: torch.device,
) -> float:
    """Compute mean negative log-likelihood (nats/token) of generated tokens under Target LM."""
    if not output_ids:
        return 0.0
    full_ids = torch.tensor([prompt_ids + output_ids], dtype=torch.long, device=device)
    logits = target_model(input_ids=full_ids, use_cache=False).logits[0]  # [L_p + L_o, V]
    # Position (len(prompt_ids) - 1 + j) predicts output_ids[j]
    start = len(prompt_ids) - 1
    end = start + len(output_ids)
    pred_logits = logits[start:end, :].to(torch.float32)
    targets = torch.tensor(output_ids, dtype=torch.long, device=device)
    nll = F.cross_entropy(pred_logits, targets, reduction="mean")
    return float(nll.item())


def common_prefix_ratio(a: list[int], b: list[int]) -> float:
    if not a and not b:
        return 1.0
    denom = max(len(a), len(b), 1)
    matched = 0
    for x, y in zip(a, b):
        if x == y:
            matched += 1
        else:
            break
    return matched / denom


def summarize_records(records: list[dict[str, Any]], baseline_tps_by_id: dict[str, float] | None = None) -> dict[str, Any]:
    """Aggregate per-prompt benchmark records overall and by domain."""
    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {}
        total_tokens = sum(r["num_tokens"] for r in items)
        total_time = sum(r["elapsed_sec"] for r in items)
        total_drafted = sum(r["drafted_tokens"] for r in items)
        total_accepted = sum(r["accepted_tokens"] for r in items)
        total_target_passes = sum(r["target_passes"] for r in items)
        total_steps = sum(r["total_steps"] for r in items)
        total_all_acc = sum(r["all_accepted_steps"] for r in items)

        agg_tps = total_tokens / max(total_time, 1e-9)
        mean_tps = sum(r["tokens_per_sec"] for r in items) / len(items)
        mean_ttft = sum(r["ttft_sec"] for r in items) / len(items)
        mean_nll = sum(r["target_nll"] for r in items) / len(items)

        res: dict[str, Any] = {
            "num_prompts": len(items),
            "total_tokens": total_tokens,
            "total_elapsed_sec": round(total_time, 4),
            "aggregate_tokens_per_sec": round(agg_tps, 2),
            "mean_tokens_per_sec": round(mean_tps, 2),
            "mean_ttft_ms": round(mean_ttft * 1000.0, 2),
            "acceptance_rate": round(total_accepted / max(total_drafted, 1), 4) if total_drafted > 0 else 0.0,
            "all_accepted_fraction": round(total_all_acc / max(total_steps, 1), 4) if total_drafted > 0 else 0.0,
            "tokens_per_target_pass": round(total_tokens / max(total_target_passes, 1), 3),
            "mean_target_nll": round(mean_nll, 4),
            "mean_target_ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        }
        if "exact_match" in items[0]:
            res["exact_match_rate"] = round(sum(1 for r in items if r["exact_match"]) / len(items), 4)
            res["mean_prefix_match_ratio"] = round(sum(r["prefix_match_ratio"] for r in items) / len(items), 4)
        if baseline_tps_by_id:
            base_time = sum(r["baseline_elapsed_sec"] for r in items)
            base_tokens = sum(r["baseline_num_tokens"] for r in items)
            base_agg_tps = base_tokens / max(base_time, 1e-9)
            res["speedup_vs_vanilla"] = round(agg_tps / max(base_agg_tps, 1e-9), 3)
            res["mean_prompt_speedup"] = round(
                sum(r["tokens_per_sec"] / max(baseline_tps_by_id[r["id"]], 1e-9) for r in items) / len(items),
                3,
            )
        else:
            res["speedup_vs_vanilla"] = 1.0
            res["mean_prompt_speedup"] = 1.0
        return res

    domains = sorted({r["domain"] for r in records})
    return {
        "overall": _agg(records),
        "by_domain": {d: _agg([r for r in records if r["domain"] == d]) for d in domains},
        "records": records,
    }


def _record_from_output(
    prompt_item: dict[str, str],
    out: GenerationOutput,
    target_nll: float,
    ref_out: GenerationOutput | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": prompt_item["id"],
        "domain": prompt_item["domain"],
        "prompt_tokens": len(out.prompt_ids),
        "num_tokens": out.num_generated_tokens,
        "elapsed_sec": round(out.elapsed_sec, 5),
        "ttft_sec": round(out.ttft_sec, 5),
        "tokens_per_sec": round(out.tokens_per_sec, 3),
        "target_passes": out.target_forward_passes,
        "draft_passes": out.draft_forward_passes,
        "drafted_tokens": out.total_drafted_tokens,
        "accepted_tokens": out.total_accepted_tokens,
        "acceptance_rate": round(out.acceptance_rate, 4),
        "all_accepted_steps": out.all_accepted_steps,
        "total_steps": out.total_steps,
        "tokens_per_target_pass": round(out.tokens_per_target_pass, 3),
        "target_nll": round(target_nll, 5),
    }
    if ref_out is not None:
        rec["exact_match"] = out.output_ids == ref_out.output_ids
        rec["prefix_match_ratio"] = round(common_prefix_ratio(out.output_ids, ref_out.output_ids), 4)
        rec["baseline_elapsed_sec"] = ref_out.elapsed_sec
        rec["baseline_num_tokens"] = ref_out.num_generated_tokens
    return rec


def run_kl_monte_carlo_experiment(num_max_trials: int = 30000) -> dict[str, Any]:
    """Analytical Monte Carlo proof comparing Lossless Residual Resampling vs. Naive Biased Resampling."""
    vocab_size = 5
    target_logits = torch.tensor(
        [
            [2.1, 0.5, -0.8, 1.3, -0.2],
            [-0.5, 1.8, 0.9, -1.1, 0.4],
            [0.2, -0.7, 2.4, 0.6, -0.3],
            [1.0, 1.1, -0.4, -0.9, 1.7],
            [-1.2, 0.3, 0.8, 2.0, 0.1],
        ],
        dtype=torch.float32,
    )
    draft_logits = torch.tensor(
        [
            [-1.0, 2.5, 1.2, -0.5, 0.8],
            [2.2, -0.9, 0.1, 1.5, -0.4],
            [-0.8, 1.9, -1.2, 0.4, 2.0],
            [0.1, -1.5, 2.6, 1.0, -0.7],
            [1.7, 1.4, -0.6, -1.3, 0.9],
        ],
        dtype=torch.float32,
    )

    class TabularLM:
        def __init__(self, table: torch.Tensor) -> None:
            self.table = table
            self.config = SimpleNamespace(vocab_size=vocab_size)
            self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def parameters(self):
            yield self._p

        def __call__(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
            new_len = get_cache_seq_length(past_key_values) + input_ids.shape[1]
            kv = ((torch.zeros((1, 1, new_len, 1)), torch.zeros((1, 1, new_len, 1))),)
            return SimpleNamespace(logits=self.table[input_ids % vocab_size], past_key_values=kv)

    temperature = 1.0
    p_trans = torch.softmax(target_logits / temperature, dim=-1)
    q_trans = torch.softmax(draft_logits / temperature, dim=-1)
    prompt = [0, 1, 2, 0, 1]  # ends with 1

    p_joint = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
    for y1 in range(vocab_size):
        for y2 in range(vocab_size):
            p_joint[y1, y2] = float(p_trans[1, y1].item()) * float(p_trans[y1, y2].item())

    checkpoints = [100, 300, 1000, 3000, 10000, num_max_trials]
    target_lm = TabularLM(target_logits)
    draft_lm = TabularLM(draft_logits)

    methods: dict[str, Any] = {
        "lossless_small_lm": SpeculativeDecoder(target_lm, SmallModelDrafter(draft_lm)),
        "lossless_prompt_lookup": SpeculativeDecoder(target_lm, PromptLookupDrafter(max_ngram=3, min_ngram=2)),
    }

    results: dict[str, list[dict[str, float]]] = {
        "lossless_small_lm": [],
        "lossless_prompt_lookup": [],
        "naive_biased_resample": [],
    }

    def _kl_and_tv(counts: torch.Tensor, n: int) -> tuple[float, float]:
        emp = counts / float(n)
        kl = 0.0
        for i in range(vocab_size):
            for j in range(vocab_size):
                e_v = float(emp[i, j].item())
                p_v = float(p_joint[i, j].item())
                if e_v > 0.0:
                    kl += e_v * math.log(e_v / p_v)
        tv = 0.5 * float((emp - p_joint).abs().sum().item())
        return kl, tv

    for m_idx, (name, dec) in enumerate(methods.items()):
        counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
        cp_set = set(checkpoints)
        for t in range(1, num_max_trials + 1):
            out = dec.generate(prompt, max_new_tokens=2, k=2, temperature=temperature, stop_on_eos=False, seed=500000 * (m_idx + 1) + t)
            counts[out.output_ids[0], out.output_ids[1]] += 1.0
            if t in cp_set:
                kl, tv = _kl_and_tv(counts, t)
                results[name].append({"trials": t, "kl_divergence": round(kl, 6), "tv_distance": round(tv, 6)})

    # Negative control: naive resampling directly from p(x) upon rejection instead of residual norm(max(0, p - q))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(777777)
    naive_counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
    cp_set = set(checkpoints)
    for t in range(1, num_max_trials + 1):
        d1 = sample_from_probs(q_trans[1], generator=gen)
        acc1 = min(1.0, float(p_trans[1, d1].item()) / float(q_trans[1, d1].item()))
        if float(torch.rand(1, generator=gen).item()) < acc1:
            y1 = d1
        else:
            # FLAWED: resampling from p_trans[1] instead of residual max(0, p - q)!
            y1 = sample_from_probs(p_trans[1], generator=gen)

        d2 = sample_from_probs(q_trans[y1], generator=gen)
        acc2 = min(1.0, float(p_trans[y1, d2].item()) / float(q_trans[y1, d2].item()))
        if float(torch.rand(1, generator=gen).item()) < acc2:
            y2 = d2
        else:
            y2 = sample_from_probs(p_trans[y1], generator=gen)

        naive_counts[y1, y2] += 1.0
        if t in cp_set:
            kl, tv = _kl_and_tv(naive_counts, t)
            results["naive_biased_resample"].append(
                {"trials": t, "kl_divergence": round(kl, 6), "tv_distance": round(tv, 6)}
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Speculative Decoding evaluation & ablation suite.")
    parser.add_argument("--ckpt-root", type=Path, default=Path("/cpfs01/cuidi/ckpts/specdec"))
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "eval_prompts.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--ablation-prompts-per-domain", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    dt = resolve_dtype("bfloat16", dev)

    prompts_all: list[dict[str, str]] = json.loads(args.prompts.read_text(encoding="utf-8"))
    # Balanced subset for multi-point sweeps (K sweep & Temperature sweep)
    ablation_subset: list[dict[str, str]] = []
    for dom in ("writing", "code", "summarization"):
        dom_items = [p for p in prompts_all if p["domain"] == dom][: args.ablation_prompts_per_domain]
        ablation_subset.extend(dom_items)

    env_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "dtype": str(dt),
        "max_new_tokens": args.max_new_tokens,
        "num_prompts_full": len(prompts_all),
        "num_prompts_ablation": len(ablation_subset),
    }
    (args.output_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    print("[Env]", json.dumps(env_info, ensure_ascii=False), flush=True)

    # 0. Analytical Monte Carlo KL Losslessness Convergence
    print("\n=== [Stage 0] Running Monte Carlo KL Losslessness Convergence ===", flush=True)
    kl_res = run_kl_monte_carlo_experiment(num_max_trials=30000)
    (args.output_dir / "ablation_kl_lossless.json").write_text(json.dumps(kl_res, indent=2), encoding="utf-8")
    print("[Stage 0 Done]", {k: v[-1] for k, v in kl_res.items()}, flush=True)

    # 1. Primary Family: Qwen3-8B Target + {Prompt Lookup, Qwen3-0.6B, Qwen3-1.7B}
    qwen3_target_dir = str(args.ckpt_root / "Qwen3-8B")
    qwen3_draft_06b_dir = str(args.ckpt_root / "Qwen3-0.6B")
    qwen3_draft_17b_dir = str(args.ckpt_root / "Qwen3-1.7B")

    print("\n=== [Stage 1] Loading Qwen3-8B Target & Drafts ===", flush=True)
    q3_target, q3_tok, _ = load_model_and_tokenizer(qwen3_target_dir, device=dev, dtype=dt)
    q3_draft_06b = AutoModelForCausalLM.from_pretrained(qwen3_draft_06b_dir, torch_dtype=dt).to(dev).eval()
    q3_draft_17b = AutoModelForCausalLM.from_pretrained(qwen3_draft_17b_dir, torch_dtype=dt).to(dev).eval()

    encoded_q3: dict[str, list[int]] = {}
    for item in prompts_all:
        formatted = format_chat_prompt(q3_tok, item["prompt"], enable_thinking=False)
        encoded_q3[item["id"]] = q3_tok.encode(formatted, add_special_tokens=False)

    vanilla_q3 = VanillaDecoder(q3_target, q3_tok, device=dev)
    spec_q3_lookup = SpeculativeDecoder(q3_target, PromptLookupDrafter(max_ngram=4, min_ngram=2), q3_tok, device=dev)
    spec_q3_06b = SpeculativeDecoder(q3_target, SmallModelDrafter(q3_draft_06b, device=dev), q3_tok, device=dev)
    spec_q3_17b = SpeculativeDecoder(q3_target, SmallModelDrafter(q3_draft_17b, device=dev), q3_tok, device=dev)

    # Warmup GPU kernels
    warm_ids = encoded_q3[prompts_all[0]["id"]][:24]
    _ = vanilla_q3.generate(warm_ids, max_new_tokens=16, temperature=0.0)
    _ = spec_q3_06b.generate(warm_ids, max_new_tokens=16, k=5, temperature=0.0)
    _ = spec_q3_17b.generate(warm_ids, max_new_tokens=16, k=5, temperature=0.0)

    main_results: dict[str, Any] = {"qwen3_8b_greedy": {}, "qwen3_8b_sampling_t07": {}, "qwen25_7b_greedy": {}}

    print("\n--- [Stage 1a] Qwen3-8B Full 30-Prompt Greedy Benchmark (K=5) ---", flush=True)
    q3_vanilla_outs: dict[str, GenerationOutput] = {}
    q3_vanilla_tps: dict[str, float] = {}
    v_records: list[dict[str, Any]] = []
    for item in prompts_all:
        p_ids = encoded_q3[item["id"]]
        out = vanilla_q3.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.0)
        nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
        q3_vanilla_outs[item["id"]] = out
        q3_vanilla_tps[item["id"]] = out.tokens_per_sec
        v_records.append(_record_from_output(item, out, nll))
    main_results["qwen3_8b_greedy"]["vanilla"] = summarize_records(v_records)
    print("  Vanilla Qwen3-8B:", main_results["qwen3_8b_greedy"]["vanilla"]["overall"], flush=True)

    for variant_name, decoder in [
        ("prompt_lookup_k5", spec_q3_lookup),
        ("qwen3_0.6b_k5", spec_q3_06b),
        ("qwen3_1.7b_k5", spec_q3_17b),
    ]:
        recs: list[dict[str, Any]] = []
        for item in prompts_all:
            p_ids = encoded_q3[item["id"]]
            out = decoder.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.0)
            nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
            recs.append(_record_from_output(item, out, nll, ref_out=q3_vanilla_outs[item["id"]]))
        main_results["qwen3_8b_greedy"][variant_name] = summarize_records(recs, baseline_tps_by_id=q3_vanilla_tps)
        print(f"  {variant_name}:", main_results["qwen3_8b_greedy"][variant_name]["overall"], flush=True)

    print("\n--- [Stage 1b] Qwen3-8B Full 30-Prompt Sampling Benchmark (T=0.7, top_p=0.9, K=5) ---", flush=True)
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
    main_results["qwen3_8b_sampling_t07"]["vanilla"] = summarize_records(vs_recs)
    print("  Vanilla Sampling (T=0.7):", main_results["qwen3_8b_sampling_t07"]["vanilla"]["overall"], flush=True)

    for variant_name, decoder in [
        ("prompt_lookup_k5", spec_q3_lookup),
        ("qwen3_0.6b_k5", spec_q3_06b),
        ("qwen3_1.7b_k5", spec_q3_17b),
    ]:
        recs = []
        for idx, item in enumerate(prompts_all):
            p_ids = encoded_q3[item["id"]]
            out = decoder.generate(
                p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.7, top_p=0.9, seed=2000 + idx
            )
            nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
            rec = _record_from_output(item, out, nll)
            rec["baseline_elapsed_sec"] = vs_outs[item["id"]].elapsed_sec
            rec["baseline_num_tokens"] = vs_outs[item["id"]].num_generated_tokens
            recs.append(rec)
        main_results["qwen3_8b_sampling_t07"][variant_name] = summarize_records(recs, baseline_tps_by_id=vs_tps)
        print(f"  {variant_name} (T=0.7):", main_results["qwen3_8b_sampling_t07"][variant_name]["overall"], flush=True)

    (args.output_dir / "main_table.json").write_text(json.dumps(main_results, indent=2), encoding="utf-8")

    # 2. Ablation on Draft Horizon K in {1, 2, 3, 4, 5, 6, 8}
    print("\n=== [Stage 2] Ablation on Draft Length K in {1, 2, 3, 4, 5, 6, 8} ===", flush=True)
    k_values = [1, 2, 3, 4, 5, 6, 8]
    sub_base_outs = {p["id"]: q3_vanilla_outs[p["id"]] for p in ablation_subset}
    sub_base_tps = {p["id"]: q3_vanilla_tps[p["id"]] for p in ablation_subset}
    ablation_k: dict[str, Any] = {
        "vanilla_baseline": summarize_records(
            [r for r in v_records if r["id"] in sub_base_outs]
        )["overall"],
        "sweeps": {"qwen3_0.6b": [], "qwen3_1.7b": [], "prompt_lookup": []},
    }

    for k_val in k_values:
        for sweep_key, decoder in [
            ("qwen3_0.6b", spec_q3_06b),
            ("qwen3_1.7b", spec_q3_17b),
            ("prompt_lookup", spec_q3_lookup),
        ]:
            recs = []
            for item in ablation_subset:
                p_ids = encoded_q3[item["id"]]
                out = decoder.generate(p_ids, max_new_tokens=args.max_new_tokens, k=k_val, temperature=0.0)
                recs.append(_record_from_output(item, out, 0.0, ref_out=sub_base_outs[item["id"]]))
            summary = summarize_records(recs, baseline_tps_by_id=sub_base_tps)["overall"]
            summary["k"] = k_val
            ablation_k["sweeps"][sweep_key].append(summary)
            print(f"  K={k_val} | {sweep_key}: speedup={summary['speedup_vs_vanilla']}x, acc={summary['acceptance_rate']}", flush=True)

    (args.output_dir / "ablation_k.json").write_text(json.dumps(ablation_k, indent=2), encoding="utf-8")

    # 3. Ablation on Sampling Temperature T in {0.0, 0.3, 0.7, 1.0, 1.3}
    print("\n=== [Stage 3] Ablation on Sampling Temperature T in {0.0, 0.3, 0.7, 1.0, 1.3} ===", flush=True)
    temps = [0.0, 0.3, 0.7, 1.0, 1.3]
    ablation_temp: dict[str, list[dict[str, Any]]] = {"qwen3_0.6b_k5": [], "qwen3_1.7b_k5": []}
    for temp in temps:
        # Measure baseline at this temperature on subset
        t_base_outs: dict[str, GenerationOutput] = {}
        t_base_tps: dict[str, float] = {}
        for idx, item in enumerate(ablation_subset):
            p_ids = encoded_q3[item["id"]]
            b_out = vanilla_q3.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=temp, seed=4000 + idx)
            t_base_outs[item["id"]] = b_out
            t_base_tps[item["id"]] = b_out.tokens_per_sec

        for key_name, decoder in [("qwen3_0.6b_k5", spec_q3_06b), ("qwen3_1.7b_k5", spec_q3_17b)]:
            recs = []
            for idx, item in enumerate(ablation_subset):
                p_ids = encoded_q3[item["id"]]
                out = decoder.generate(
                    p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=temp, seed=5000 + idx
                )
                nll = compute_target_nll(q3_target, p_ids, out.output_ids, dev)
                rec = _record_from_output(
                    item, out, nll, ref_out=t_base_outs[item["id"]] if temp == 0.0 else None
                )
                rec["baseline_elapsed_sec"] = t_base_outs[item["id"]].elapsed_sec
                rec["baseline_num_tokens"] = t_base_outs[item["id"]].num_generated_tokens
                recs.append(rec)
            summary = summarize_records(recs, baseline_tps_by_id=t_base_tps)["overall"]
            summary["temperature"] = temp
            ablation_temp[key_name].append(summary)
            print(f"  T={temp} | {key_name}: speedup={summary['speedup_vs_vanilla']}x, acc={summary['acceptance_rate']}", flush=True)

    (args.output_dir / "ablation_temp.json").write_text(json.dumps(ablation_temp, indent=2), encoding="utf-8")

    # Free Qwen3 models before loading Qwen2.5 models
    del vanilla_q3, spec_q3_lookup, spec_q3_06b, spec_q3_17b, q3_target, q3_draft_06b, q3_draft_17b
    _free_gpu()

    # 4. Cross-Family Generality + Strict FP32 Bit-Exact Audit on Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct
    q25_target_dir = str(args.ckpt_root / "Qwen2.5-7B-Instruct")
    q25_draft_dir = str(args.ckpt_root / "Qwen2.5-0.5B-Instruct")

    print("\n=== [Stage 4] Cross-Family Generality: Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct ===", flush=True)
    q25_target, q25_tok, _ = load_model_and_tokenizer(q25_target_dir, device=dev, dtype=dt)
    q25_draft = AutoModelForCausalLM.from_pretrained(q25_draft_dir, torch_dtype=dt).to(dev).eval()

    # Note: verify vocab_size padding handling in real life (Qwen2.5-7B=152064 vs Qwen2.5-0.5B=151936)!
    print(
        f"  Vocab sizes: Target={q25_target.config.vocab_size}, Draft={q25_draft.config.vocab_size}",
        flush=True,
    )

    encoded_q25: dict[str, list[int]] = {}
    for item in prompts_all:
        formatted = format_chat_prompt(q25_tok, item["prompt"], enable_thinking=False)
        encoded_q25[item["id"]] = q25_tok.encode(formatted, add_special_tokens=False)

    vanilla_q25 = VanillaDecoder(q25_target, q25_tok, device=dev)
    spec_q25_lookup = SpeculativeDecoder(q25_target, PromptLookupDrafter(max_ngram=4, min_ngram=2), q25_tok, device=dev)
    spec_q25_05b = SpeculativeDecoder(q25_target, SmallModelDrafter(q25_draft, device=dev), q25_tok, device=dev)

    warm25 = encoded_q25[prompts_all[0]["id"]][:24]
    _ = vanilla_q25.generate(warm25, max_new_tokens=16, temperature=0.0)
    _ = spec_q25_05b.generate(warm25, max_new_tokens=16, k=5, temperature=0.0)

    q25_v_outs: dict[str, GenerationOutput] = {}
    q25_v_tps: dict[str, float] = {}
    q25_v_recs: list[dict[str, Any]] = []
    for item in prompts_all:
        p_ids = encoded_q25[item["id"]]
        out = vanilla_q25.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.0)
        nll = compute_target_nll(q25_target, p_ids, out.output_ids, dev)
        q25_v_outs[item["id"]] = out
        q25_v_tps[item["id"]] = out.tokens_per_sec
        q25_v_recs.append(_record_from_output(item, out, nll))
    main_results["qwen25_7b_greedy"]["vanilla"] = summarize_records(q25_v_recs)
    print("  Vanilla Qwen2.5-7B:", main_results["qwen25_7b_greedy"]["vanilla"]["overall"], flush=True)

    for variant_name, decoder in [
        ("prompt_lookup_k5", spec_q25_lookup),
        ("qwen25_0.5b_k5", spec_q25_05b),
    ]:
        recs = []
        for item in prompts_all:
            p_ids = encoded_q25[item["id"]]
            out = decoder.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.0)
            nll = compute_target_nll(q25_target, p_ids, out.output_ids, dev)
            recs.append(_record_from_output(item, out, nll, ref_out=q25_v_outs[item["id"]]))
        main_results["qwen25_7b_greedy"][variant_name] = summarize_records(recs, baseline_tps_by_id=q25_v_tps)
        print(f"  {variant_name}:", main_results["qwen25_7b_greedy"][variant_name]["overall"], flush=True)

    # Also test Qwen2.5 sampling (T=0.7) on subset to confirm padded vocab alignment (151936 -> 152064) in sampling mode!
    q25_samp_base_tps: dict[str, float] = {}
    q25_samp_base_outs: dict[str, GenerationOutput] = {}
    for idx, item in enumerate(ablation_subset):
        p_ids = encoded_q25[item["id"]]
        b_out = vanilla_q25.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.7, top_p=0.9, seed=6000 + idx)
        q25_samp_base_outs[item["id"]] = b_out
        q25_samp_base_tps[item["id"]] = b_out.tokens_per_sec

    q25_samp_recs = []
    for idx, item in enumerate(ablation_subset):
        p_ids = encoded_q25[item["id"]]
        out = spec_q25_05b.generate(p_ids, max_new_tokens=args.max_new_tokens, k=5, temperature=0.7, top_p=0.9, seed=7000 + idx)
        nll = compute_target_nll(q25_target, p_ids, out.output_ids, dev)
        rec = _record_from_output(item, out, nll)
        rec["baseline_elapsed_sec"] = q25_samp_base_outs[item["id"]].elapsed_sec
        rec["baseline_num_tokens"] = q25_samp_base_outs[item["id"]].num_generated_tokens
        q25_samp_recs.append(rec)
    main_results["qwen25_7b_sampling_t07_subset"] = {
        "qwen25_0.5b_k5": summarize_records(q25_samp_recs, baseline_tps_by_id=q25_samp_base_tps)["overall"]
    }

    (args.output_dir / "main_table.json").write_text(json.dumps(main_results, indent=2), encoding="utf-8")

    del vanilla_q25, spec_q25_lookup, spec_q25_05b, q25_target, q25_draft
    _free_gpu()

    # 5. Strict FP32 Exact Bit-Level Greedy Audit (eliminating BF16 cuBLAS GEMV vs GEMM 1-ULP rounding)
    print("\n=== [Stage 5] Strict FP32 Exact Greedy Token-by-Token Audit (Qwen3-1.7B -> Qwen3-0.6B, 12 prompts) ===", flush=True)
    # Disable TF32 matmul approximation so FP32 GEMV and GEMM match to 1e-6!
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    fp32_target, fp32_tok, _ = load_model_and_tokenizer(qwen3_draft_17b_dir, device=dev, dtype=torch.float32)
    fp32_draft = AutoModelForCausalLM.from_pretrained(qwen3_draft_06b_dir, torch_dtype=torch.float32).to(dev).eval()
    fp32_vanilla = VanillaDecoder(fp32_target, fp32_tok, device=dev)
    fp32_spec_lm = SpeculativeDecoder(fp32_target, SmallModelDrafter(fp32_draft, device=dev), fp32_tok, device=dev)
    fp32_spec_lu = SpeculativeDecoder(fp32_target, PromptLookupDrafter(max_ngram=4, min_ngram=2), fp32_tok, device=dev)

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
    print("[Stage 5 Done] FP32 Exact Match:", audit_summary["small_lm_exact_match_rate"], audit_summary["lookup_exact_match_rate"], flush=True)
    print("\n=== ALL BENCHMARKS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
