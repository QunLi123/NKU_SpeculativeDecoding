"""Correctness + speed check for the NPU-graph path.

1. greedy token-by-token parity: HF eager (DynamicCache) vs NpuGraphStepper
2. per-step latency: eager vs graph replay
3. end-to-end: vanilla / lookup with and without the graph stepper

Run: PYTHONPATH=src python experiments/npu_graph_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec.baseline import VanillaDecoder  # noqa: E402
from specdec.drafters import PromptLookupDrafter  # noqa: E402
from specdec.npu_runner import NpuGraphStepper  # noqa: E402
from specdec.speculative import SpeculativeDecoder  # noqa: E402
from specdec.utils import format_chat_prompt  # noqa: E402

TARGET = "/data/models/Qwen2.5-7B-Instruct"
DRAFT = "/data/home/models/Qwen2.5-0.5B-Instruct"
NT = 48
K = 10

dev = torch.device("npu:0")
dt = torch.bfloat16
tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=dt, attn_implementation="eager").to(dev).eval()

prompts = json.loads((ROOT / "data" / "eval_prompts.json").read_text(encoding="utf-8"))
p = [x for x in prompts if x["domain"] == "code"][0]
ids = tok.encode(format_chat_prompt(tok, p["prompt"]), add_special_tokens=False)
print(f"prompt tokens: {len(ids)}  max_new: {NT}  K={K}", flush=True)


def timed(dec, **kw):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    out = dec.generate(ids, max_new_tokens=NT, **kw)
    torch.npu.synchronize()
    return out, time.perf_counter() - t0


# ---------------------------------------------------------------- 1. eager reference
ref_dec = VanillaDecoder(target, tok, device=dev)
ref, ref_wall = timed(ref_dec, temperature=0.0)
print("eager vanilla      %6.2f ms/token  %6.2f tok/s" % (ref_wall / len(ref.output_ids) * 1e3, len(ref.output_ids) / ref_wall), flush=True)

# ---------------------------------------------------------------- 2. graph stepper
stepper = NpuGraphStepper(target, device=dev, max_cache_len=1024, enable_compile=True, compile_shapes=(1, K + 1))
print("captured shapes:", sorted(stepper._compiled_fns), flush=True)

g_dec = VanillaDecoder(target, tok, device=dev, stepper=stepper, compile_model=True)
g, g_wall = timed(g_dec, temperature=0.0)
print("graph vanilla      %6.2f ms/token  %6.2f tok/s" % (g_wall / len(g.output_ids) * 1e3, len(g.output_ids) / g_wall), flush=True)
print("greedy parity      %d/%d tokens" % (sum(1 for a, b in zip(ref.output_ids, g.output_ids) if a == b), len(ref.output_ids)), flush=True)

# ---------------------------------------------------------------- 3. speculative
for label, use_graph in (("eager", False), ("graph", True)):
    st = stepper if use_graph else None
    dec = SpeculativeDecoder(
        target,
        PromptLookupDrafter(max_ngram=6, min_ngram=2),
        tok,
        device=dev,
        stepper=st,
        compile_model=use_graph,
        compile_k_values=(K,),
        max_cache_len=1024,
    )
    out, wall = timed(dec, k=K, temperature=0.0)
    ok = sum(1 for a, b in zip(ref.output_ids, out.output_ids) if a == b)
    print(
        "lookup %-5s       %6.2f ms/round  %6.2f tok/s  tpp=%.2f  vs eager vanilla %.2fx  parity %d/%d"
        % (
            label,
            out.elapsed_sec / max(out.target_forward_passes, 1) * 1e3,
            len(out.output_ids) / wall,
            out.tokens_per_target_pass,
            (len(out.output_ids) / wall) / (len(ref.output_ids) / ref_wall),
            ok,
            len(ref.output_ids),
        ),
        flush=True,
    )
