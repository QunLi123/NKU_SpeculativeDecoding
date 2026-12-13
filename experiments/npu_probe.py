"""Cross-platform probe: vanilla vs. speculative decoding, eager vs. NPU Graph, on Ascend.

Usage (server):
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    PYTHONPATH=src python experiments/npu_probe.py \
        --target /data/models/Qwen2.5-7B-Instruct \
        --draft  /data/home/models/Qwen2.5-0.5B-Instruct \
        --per-domain 2 --max-new-tokens 64 --k 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec.baseline import VanillaDecoder  # noqa: E402
from specdec.drafters import PromptLookupDrafter, SmallModelDrafter  # noqa: E402
from specdec.speculative import SpeculativeDecoder  # noqa: E402
from specdec.utils import (  # noqa: E402
    format_chat_prompt,
    load_model_and_tokenizer,
    resolve_device,
    resolve_dtype,
    synchronize_device,
)


def build_shapes(k: int) -> tuple[int, ...]:
    return tuple(sorted({1, k + 1}))


def run_one(decoder, ids, max_new_tokens, k=None, temperature=0.0):
    t0 = time.perf_counter()
    out = (
        decoder.generate(ids, max_new_tokens=max_new_tokens, temperature=temperature)
        if k is None
        else decoder.generate(ids, max_new_tokens=max_new_tokens, k=k, temperature=temperature)
    )
    synchronize_device(decoder.device)
    wall = time.perf_counter() - t0
    return {
        "tok_s": out.num_generated_tokens / max(out.elapsed_sec, 1e-9),
        "tok_s_wall": out.num_generated_tokens / max(wall, 1e-9),
        "ttft_ms": out.ttft_sec * 1e3,
        "tokens": out.num_generated_tokens,
        "accept": getattr(out, "acceptance_rate", None),
        "tok_per_pass": getattr(out, "tokens_per_target_pass", None),
        "target_passes": out.target_forward_passes,
        "draft_passes": out.draft_forward_passes,
        "ids": out.output_ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", default="results/npu_probe.json")
    ap.add_argument("--methods", default="vanilla,lookup,small_lm")
    ap.add_argument("--backends", default="eager,graph")
    ap.add_argument("--attn", default="eager", help="attn_implementation (eager is graph-capturable on Ascend)")
    args = ap.parse_args()

    dev = resolve_device(args.device)
    dt = resolve_dtype("bfloat16", dev)
    print(f"[Init] device={dev} dtype={dt} k={args.k} attn={args.attn}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    target = (
        AutoModelForCausalLM.from_pretrained(args.target, dtype=dt, attn_implementation=args.attn)
        .to(dev)
        .eval()
    )
    draft = None
    if "small_lm" in args.methods:
        draft = (
            AutoModelForCausalLM.from_pretrained(args.draft, dtype=dt, attn_implementation=args.attn)
            .to(dev)
            .eval()
        )

    prompts = json.loads((ROOT / "data" / "eval_prompts.json").read_text(encoding="utf-8"))
    subset = []
    for dom in ("writing", "code", "summarization"):
        subset.extend([p for p in prompts if p["domain"] == dom][: args.per_domain])
    encoded = {
        p["id"]: tok.encode(format_chat_prompt(tok, p["prompt"], enable_thinking=False), add_special_tokens=False)
        for p in subset
    }
    print(f"[Data] {len(subset)} prompts, max_new_tokens={args.max_new_tokens}", flush=True)

    results: dict[str, dict] = {}
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]

    # ---------------------------------------------------------------- warmup
    warm = encoded[subset[0]["id"]][:24]
    _ = VanillaDecoder(target, tok, device=dev).generate(warm, max_new_tokens=8, stop_on_eos=False)
    print("[Warmup] eager done", flush=True)

    stepper = None
    if "graph" in backends:
        from specdec.npu_runner import NpuGraphStepper

        stepper = NpuGraphStepper(
            target,
            device=dev,
            max_cache_len=max(2048, 128 + args.max_new_tokens + 32),
            enable_compile=True,
            compile_shapes=build_shapes(args.k),
        )
        for sh in build_shapes(args.k):
            stepper.register_compiled_shape(sh)
        print(f"[Graph] captured target shapes {build_shapes(args.k)}", flush=True)
        _ = VanillaDecoder(target, tok, device=dev, stepper=stepper, compile_model=True).generate(
            warm, max_new_tokens=8, stop_on_eos=False
        )
        print("[Warmup] graph replay done", flush=True)

    draft_graph_stepper = None
    if draft is not None and "graph" in backends:
        from specdec.npu_runner import NpuGraphStepper

        draft_graph_stepper = NpuGraphStepper(
            draft,
            device=dev,
            max_cache_len=max(2048, 128 + args.max_new_tokens + args.k + 32),
            enable_compile=True,
            compile_shapes=(1,),
        )
        print("[Graph] captured draft shape (1,)", flush=True)

    def make(method: str, backend: str):
        use_graph = backend == "graph"
        shared = stepper if use_graph else None
        if method == "vanilla":
            return VanillaDecoder(target, tok, device=dev, stepper=shared, compile_model=use_graph)
        if method == "lookup":
            return SpeculativeDecoder(
                target,
                PromptLookupDrafter(max_ngram=4, min_ngram=2),
                tok,
                device=dev,
                stepper=shared,
                compile_model=use_graph,
                compile_k_values=(args.k,),
                max_cache_len=max(2048, 128 + args.max_new_tokens + 32),
            )
        assert draft is not None
        drafter = (
            SmallModelDrafter(draft, device=dev, stepper=draft_graph_stepper, compile_model=use_graph)
            if use_graph
            else SmallModelDrafter(draft, device=dev)
        )
        return SpeculativeDecoder(
            target,
            drafter,
            tok,
            device=dev,
            stepper=shared,
            compile_model=use_graph,
            compile_k_values=(args.k,),
            max_cache_len=max(2048, 128 + args.max_new_tokens + 32),
        )

    # ---------------------------------------------------------------- measure
    for backend in backends:
        for method in methods:
            if backend == "graph" and method == "vanilla" and stepper is None:
                continue
            key = f"{method}_{backend}"
            print(f"\n=== {key} ===", flush=True)
            dec = make(method, backend)
            rows = []
            for p in subset:
                r = run_one(dec, encoded[p["id"]], args.max_new_tokens, k=None if method == "vanilla" else args.k)
                r["id"] = p["id"]
                r["domain"] = p["domain"]
                rows.append(r)
                print(
                    f"  {p['id']:<12} {r['tok_s']:7.2f} tok/s  ttft={r['ttft_ms']:6.1f}ms"
                    f"  passes={r['target_passes']:3d}"
                    + (f"  acc={r['accept']:.3f} tok/pass={r['tok_per_pass']:.2f}" if r["accept"] is not None else ""),
                    flush=True,
                )
            total_tok = sum(r["tokens"] for r in rows)
            total_sec = sum(r["tokens"] / r["tok_s"] for r in rows)
            results[key] = {
                "agg_tok_s": total_tok / total_sec,
                "mean_tok_s": sum(r["tok_s"] for r in rows) / len(rows),
                "mean_ttft_ms": sum(r["ttft_ms"] for r in rows) / len(rows),
                "accept": (sum(r["accept"] for r in rows if r["accept"] is not None) / len(rows))
                if any(r["accept"] is not None for r in rows)
                else None,
                "tok_per_pass": (sum(r["tok_per_pass"] for r in rows if r["tok_per_pass"] is not None) / len(rows))
                if any(r["tok_per_pass"] is not None for r in rows)
                else None,
                "greedy_ids_match_vanilla": None,
                "rows": rows,
            }

    ref = results.get("vanilla_eager", {}).get("rows")
    if ref:
        for key, res in results.items():
            res["greedy_ids_match_vanilla"] = sum(
                1 for a, b in zip(res["rows"], ref) if a.get("ids") == b.get("ids")
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ SUMMARY ================")
    base = results.get("vanilla_eager", {}).get("agg_tok_s")
    for key, r in results.items():
        sp = f"  vs eager vanilla {r['agg_tok_s'] / base:.2f}x" if base else ""
        print(
            f"{key:<18} agg {r['agg_tok_s']:7.2f} tok/s  mean {r['mean_tok_s']:7.2f}"
            f"  ttft {r['mean_ttft_ms']:6.1f}ms{sp}"
        )
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
