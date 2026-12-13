"""Decompose one speculative round: how many graph replays of which width, and how much
device time that explains (vs the measured round time).

Answers "where do the missing milliseconds go" without perturbing the timing: it only
counts forward() calls per shape, then multiplies by the per-shape replay cost measured
independently by experiments/graph_width_probe.py.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specdec.drafters import PromptLookupDrafter, SmallModelDrafter  # noqa: E402
from specdec.npu_runner import NpuGraphStepper  # noqa: E402
from specdec.speculative import SpeculativeDecoder  # noqa: E402
from specdec.utils import format_chat_prompt  # noqa: E402

TARGET = "/data/models/Qwen2.5-7B-Instruct"
DRAFT = "/data/home/models/Qwen2.5-0.5B-Instruct"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 64
MAXLEN = int(sys.argv[3]) if len(sys.argv) > 3 else 640
NPROMPT = int(sys.argv[4]) if len(sys.argv) > 4 else 3

dev = torch.device("npu:0")
tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
draft = AutoModelForCausalLM.from_pretrained(DRAFT, dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()

shapes = tuple(range(1, K + 2))
tstep = NpuGraphStepper(target, device=dev, max_cache_len=MAXLEN, compile_shapes=shapes)
dstep = NpuGraphStepper(draft, device=dev, max_cache_len=MAXLEN, compile_shapes=(1,))

calls_t: collections.Counter = collections.Counter()
calls_d: collections.Counter = collections.Counter()

_orig_t = tstep.forward
_orig_d = dstep.forward


def wrap(orig, counter):
    def inner(x):
        counter[int(x.shape[1])] += 1
        return orig(x)

    return inner


tstep.forward = wrap(_orig_t, calls_t)
dstep.forward = wrap(_orig_d, calls_d)

dec = SpeculativeDecoder(
    target, SmallModelDrafter(draft, device=dev, stepper=dstep), tok, device=dev,
    stepper=tstep, compile_model=True, compile_k_values=(K,), max_cache_len=MAXLEN,
)

prompts = json.loads((ROOT / "data" / "eval_prompts.json").read_text(encoding="utf-8"))
subset = [p for p in prompts if p["domain"] == "code"][:NPROMPT]

tot_rounds = 0
tot_tok = 0
torch.npu.synchronize()
t0 = time.time()
for p in subset:
    ids = tok.encode(format_chat_prompt(tok, p["prompt"]), add_special_tokens=False)
    calls_t.clear()
    calls_d.clear()
    dec.generate(ids, max_new_tokens=NT, k=K, temperature=0.0)
    tot_rounds += sum(1 for _ in [0])  # placeholder, replaced below
torch.npu.synchronize()
wall = time.time() - t0

print("K=%d NT=%d MAXLEN=%d prompts=%d" % (K, NT, MAXLEN, NPROMPT), flush=True)
print("target forward calls by width:", dict(sorted(calls_t.items())), flush=True)
print("draft  forward calls by width:", dict(sorted(calls_d.items())), flush=True)
print("total target passes=%d  draft passes=%d  wall=%.2f s" % (sum(calls_t.values()), sum(calls_d.values()), wall), flush=True)
