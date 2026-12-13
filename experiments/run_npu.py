"""Ascend NPU benchmark suite for the speculative decoding engine.

This is the NPU counterpart of ``experiments/run_compiled_benchmark.py`` and emits
*exactly the same result schema*, so ``experiments/plot_results.py`` and any existing
analysis can consume Ascend runs without modification::

    {"<target>_npu_<tag>": {"vanilla": {"overall": {...}, "by_domain": {...}, "records": [...]},
                            "prompt_lookup_k10": {...}, ...}}

Fairness contract (all variants share it):
  * same container / dtype / ``attn_implementation``
  * same ``TASK_QUEUE_ENABLE`` (set the env var outside, see NPU_PORT.md)
  * same prompt subset, same greedy decoding, same ``(L-1)`` KV-cache rollback path
  * only the drafter and K differ

Usage::

    TASK_QUEUE_ENABLE=2 PYTHONPATH=src python experiments/run_npu.py \
        --target /data/models/Qwen2.5-7B-Instruct \
        --draft  /data/home/models/Qwen2.5-0.5B-Instruct \
        --per-domain 4 --max-new-tokens 96 \
        --configs vanilla,lookup:10,lookup:10:6,small:2 \
        --out results/npu_qwen25_7b_tq2.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec.baseline import VanillaDecoder  # noqa: E402
from specdec.drafters import PromptLookupDrafter, SmallModelDrafter  # noqa: E402
from specdec.speculative import SpeculativeDecoder  # noqa: E402
from specdec.utils import format_chat_prompt, resolve_device, resolve_dtype, synchronize_device  # noqa: E402

DOMAINS = ("writing", "code", "summarization")


def compute_target_nll(target_model: Any, prompt_ids: list[int], output_ids: list[int], device: torch.device) -> float:
    """Teacher-forced mean NLL (nats/token) of the generated tokens under the target LM."""
    if not output_ids:
        return 0.0
    full_ids = torch.tensor([prompt_ids + output_ids], dtype=torch.long, device=device)
    logits = target_model(input_ids=full_ids, use_cache=False).logits[0]
    start = len(prompt_ids) - 1
    pred_logits = logits[start : start + len(output_ids), :].to(torch.float32)
    targets = torch.tensor(output_ids, dtype=torch.long, device=device)
    return float(torch.nn.functional.cross_entropy(pred_logits, targets, reduction="mean").item())


def prefix_match_ratio(a: list[int], b: list[int]) -> float:
    """Length of the longest common prefix divided by the shorter sequence length."""
    if not a or not b:
        return 0.0
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / min(len(a), len(b))


def build_decoder(cfg: str, target, tok, draft, dev: torch.device, stepper=None, draft_stepper=None):
    """Parse ``name[:k[:ngram]]`` into ``(decoder, k, label)``; labels follow run_compiled_benchmark.py."""
    parts = cfg.split(":")
    name = parts[0]
    k = int(parts[1]) if len(parts) > 1 else 5
    if name == "vanilla":
        return VanillaDecoder(target, tok, device=dev, stepper=stepper, compile_model=stepper is not None), None, "vanilla"
    if name == "lookup":
        ngram = int(parts[2]) if len(parts) > 2 else 4
        dec = SpeculativeDecoder(
            target,
            PromptLookupDrafter(max_ngram=ngram, min_ngram=2),
            tok,
            device=dev,
            stepper=stepper,
            compile_model=stepper is not None,
            compile_k_values=(k,),
        )
        return dec, k, f"prompt_lookup_k{k}" + (f"_ng{ngram}" if ngram != 4 else "")
    if name == "small":
        drafter = SmallModelDrafter(
            draft, device=dev, stepper=draft_stepper, compile_model=draft_stepper is not None
        )
        dec = SpeculativeDecoder(
            target,
            drafter,
            tok,
            device=dev,
            stepper=stepper,
            compile_model=stepper is not None,
            compile_k_values=(k,),
        )
        return dec, k, f"small_lm_k{k}"
    raise ValueError(f"unknown config: {cfg}")


def aggregate(rows: list[dict[str, Any]], vanilla_rows: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    total_tokens = sum(r["num_tokens"] for r in rows)
    total_sec = sum(r["elapsed_sec"] for r in rows)

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        tok = sum(r["num_tokens"] for r in subset)
        sec = sum(r["elapsed_sec"] for r in subset)
        out = {
            "num_prompts": len(subset),
            "total_tokens": tok,
            "total_elapsed_sec": round(sec, 4),
            "aggregate_tokens_per_sec": round(tok / sec, 2) if sec > 0 else 0.0,
            "mean_tokens_per_sec": round(sum(r["tokens_per_sec"] for r in subset) / len(subset), 2),
            "mean_ttft_ms": round(sum(r["ttft_sec"] for r in subset) / len(subset) * 1e3, 2),
            "acceptance_rate": round(sum(r["acceptance_rate"] for r in subset) / len(subset), 4),
            "all_accepted_fraction": round(sum(r["all_accepted_fraction"] for r in subset) / len(subset), 4),
            "tokens_per_target_pass": round(sum(r["tokens_per_target_pass"] for r in subset) / len(subset), 3),
            "mean_target_nll": round(sum(r["target_nll"] for r in subset) / len(subset), 4),
        }
        out["mean_target_ppl"] = round(float(torch.exp(torch.tensor(out["mean_target_nll"])).item()), 3)
        if vanilla_rows is not None:
            base = [vanilla_rows[r["id"]] for r in subset]
            b_tok = sum(r["num_tokens"] for r in base)
            b_sec = sum(r["elapsed_sec"] for r in base)
            base_agg = b_tok / b_sec if b_sec > 0 else 0.0
            out["speedup_vs_vanilla"] = round((tok / sec) / base_agg, 3) if base_agg > 0 else 1.0
            out["mean_prompt_speedup"] = round(
                sum(
                    (r["tokens_per_sec"] / b["tokens_per_sec"]) if b["tokens_per_sec"] > 0 else 1.0
                    for r, b in zip(subset, base)
                )
                / len(subset),
                3,
            )
            out["exact_match_rate"] = round(
                sum(1 for r, b in zip(subset, base) if r["output_ids"] == b["output_ids"]) / len(subset), 4
            )
            out["mean_prefix_match_ratio"] = round(
                sum(prefix_match_ratio(r["output_ids"], b["output_ids"]) for r, b in zip(subset, base)) / len(subset),
                4,
            )
        return out

    return {
        "overall": block(rows),
        "by_domain": {d: block([r for r in rows if r["domain"] == d]) for d in DOMAINS if any(r["domain"] == d for r in rows)},
        "records": [
            {k: v for k, v in r.items() if k != "output_ids"} for r in rows
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Ascend NPU speculative decoding benchmark (schema-compatible with run_compiled_benchmark.py)")
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--prompts", type=Path, default=ROOT / "data" / "eval_prompts.json")
    ap.add_argument("--per-domain", type=int, default=4, help="prompts per domain (4 => full 12-prompt balanced set)")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--attn", default="sdpa", help="attn_implementation; sdpa is ~15%% faster than eager on 910B2")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16 | float32 (float32 is the losslessness oracle)")
    ap.add_argument("--configs", default="vanilla,lookup:10,small:2")
    ap.add_argument("--graph", action="store_true", help="use the NPU-graph stepper (captured steps)")
    ap.add_argument("--max-cache-len", type=int, default=1024)
    ap.add_argument("--suite-key", default=None, help="top-level key in the JSON (default: <target>_npu)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = resolve_device(args.device)
    dt = resolve_dtype(args.dtype, dev)
    tq = __import__("os").environ.get("TASK_QUEUE_ENABLE", "unset")

    tok = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        args.target, dtype=dt, attn_implementation=args.attn, trust_remote_code=True
    ).to(dev).eval()
    draft = None
    if args.draft:
        draft = AutoModelForCausalLM.from_pretrained(
            args.draft, dtype=dt, attn_implementation=args.attn, trust_remote_code=True
        ).to(dev).eval()

    stepper = None
    draft_stepper = None
    if args.graph:
        from specdec.npu_runner import NpuGraphStepper

        # Capture every verify width the decoder can ask for: boundary clipping makes
        # step_k = min(k, remaining-1) shrink near EOS/max_new_tokens, and a missing shape would
        # silently fall back to the (much slower) eager hand-written step.
        shapes = {1}
        for c in args.configs.split(","):
            parts = c.split(":")
            if parts[0] in ("lookup", "small") and len(parts) > 1:
                shapes.update(range(1, int(parts[1]) + 2))
        stepper = NpuGraphStepper(
            target, device=dev, max_cache_len=args.max_cache_len, enable_compile=True, compile_shapes=tuple(sorted(shapes))
        )
        if draft is not None:
            draft_stepper = NpuGraphStepper(
                draft, device=dev, max_cache_len=args.max_cache_len, enable_compile=True, compile_shapes=(1,)
            )
        print("[Graph] captured shapes:", sorted(stepper._compiled_fns), flush=True)

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    subset: list[dict[str, str]] = []
    for dom in DOMAINS:
        subset.extend([p for p in prompts if p["domain"] == dom][: args.per_domain])
    encoded = {
        p["id"]: tok.encode(format_chat_prompt(tok, p["prompt"]), add_special_tokens=False) for p in subset
    }

    env_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(dev),
        "device_name": torch.npu.get_device_name(0) if dev.type == "npu" else str(dev),
        "dtype": str(dt),
        "attn_implementation": args.attn,
        "task_queue_enable": tq,
        "cann": __import__("os").environ.get("ASCEND_HOME_PATH", "unset"),
        "max_new_tokens": args.max_new_tokens,
        "num_prompts": len(subset),
        "data_parallelism": 1,
        "npu_graph": bool(args.graph),
        "max_cache_len": args.max_cache_len,
    }
    print("[Env]", json.dumps(env_info, ensure_ascii=False), flush=True)

    results: dict[str, dict[str, Any]] = {}
    vanilla_rows: dict[str, dict[str, Any]] | None = None
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    if configs and not configs[0].startswith("vanilla"):
        configs = ["vanilla", *configs]

    for cfg in configs:
        dec, k, label = build_decoder(cfg, target, tok, draft, dev, stepper, draft_stepper)
        rows: list[dict[str, Any]] = []
        for p in subset:
            ids = encoded[p["id"]]
            synchronize_device(dev)
            t0 = time.perf_counter()
            out = (
                dec.generate(ids, max_new_tokens=args.max_new_tokens, temperature=0.0)
                if k is None
                else dec.generate(ids, max_new_tokens=args.max_new_tokens, k=k, temperature=0.0)
            )
            synchronize_device(dev)
            wall = time.perf_counter() - t0
            rows.append(
                {
                    "id": p["id"],
                    "domain": p["domain"],
                    "prompt_tokens": len(ids),
                    "num_tokens": out.num_generated_tokens,
                    "elapsed_sec": wall,
                    "ttft_sec": out.ttft_sec,
                    "tokens_per_sec": out.num_generated_tokens / wall,
                    "target_passes": out.target_forward_passes,
                    "draft_passes": out.draft_forward_passes,
                    "acceptance_rate": out.acceptance_rate,
                    "all_accepted_fraction": out.all_accepted_fraction,
                    "tokens_per_target_pass": out.tokens_per_target_pass,
                    "target_nll": compute_target_nll(target, ids, out.output_ids, dev),
                    "output_ids": out.output_ids,
                }
            )
        if cfg == "vanilla":
            vanilla_rows = {r["id"]: r for r in rows}
        results[label] = aggregate(rows, None if cfg == "vanilla" else vanilla_rows)
        ov = results[label]["overall"]
        print(
            "RESULT %-14s agg=%6.2f mean=%6.2f ttft=%6.1f acc=%.3f tpp=%.2f ppl=%.3f%s"
            % (
                label,
                ov["aggregate_tokens_per_sec"],
                ov["mean_tokens_per_sec"],
                ov["mean_ttft_ms"],
                ov["acceptance_rate"],
                ov["tokens_per_target_pass"],
                ov["mean_target_ppl"],
                ("  speedup=%.2fx match=%.2f" % (ov["speedup_vs_vanilla"], ov["exact_match_rate"]))
                if "speedup_vs_vanilla" in ov
                else "",
            ),
            flush=True,
        )
        for dom, ovd in results[label]["by_domain"].items():
            print(
                "   %-14s %6.2f tok/s  tpp=%.2f%s"
                % (
                    dom,
                    ovd["aggregate_tokens_per_sec"],
                    ovd["tokens_per_target_pass"],
                    ("  %.2fx" % ovd["speedup_vs_vanilla"]) if "speedup_vs_vanilla" in ovd else "",
                ),
                flush=True,
            )

    auto = Path(args.target).name.lower().replace("-", "_").replace(".", "")
    suite_key = args.suite_key or f"{auto}_npu"
    payload = {"environment": env_info, suite_key: results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {args.out} (suite_key={suite_key})", flush=True)


if __name__ == "__main__":
    main()
