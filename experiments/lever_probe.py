"""Measure where a single Ascend decode step spends its time (the "lever" probe).

Answers three questions that decide where to optimise on 910B2:

1. ``attn_implementation``: eager vs sdpa      -> how much of the step is attention plumbing
2. ``TASK_QUEUE_ENABLE`` 0/1/2 (set *outside*) -> how much is host-side op dispatch
3. host<->device round-trip cost               -> is per-token ``.item()``/``.tolist()`` worth fixing?

Usage::

    docker run ... -e TASK_QUEUE_ENABLE=2 ... <image> bash -lc \
      'cd /repo && PYTHONPATH=/pylibs:/repo/src:$PYTHONPATH \
       python experiments/lever_probe.py /data/models/Qwen2.5-7B-Instruct eager,sdpa'

Prints ``RESULT`` lines only (grep-able), e.g. ``RESULT step_ms(sdpa)=29.82``.
Measured on 910B2/CANN 8.3: eager 48.83 -> sdpa 41.58 -> +TASK_QUEUE_ENABLE=2 29.82 ms,
while ``item()``/``tolist()``/``synchronize()`` all cost <0.04 ms (i.e. not worth optimising).
"""

from __future__ import annotations

import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1]
IMPLS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["eager", "sdpa"]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 12

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok("hello world " * 20, return_tensors="pt").input_ids.npu()


def bench_step(model: torch.nn.Module, n: int = STEPS) -> float:
    """Median-free mean ms of one decode step (sync-bracketed, 3 warmup steps)."""
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(3):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range(n):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.npu.synchronize()
        return (time.time() - t0) / n * 1e3


for impl in IMPLS:
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=impl)
        .to("npu")
        .eval()
    )
    print("RESULT step_ms(%s)=%.2f" % (impl, bench_step(model)), flush=True)
    del model
    torch.npu.empty_cache()

x = torch.ones(1, device="npu")
t8 = torch.ones(8, device="npu")
torch.npu.synchronize()

t0 = time.time()
for _ in range(100):
    x.item()
print("RESULT item_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))

t0 = time.time()
for _ in range(100):
    t8.tolist()
print("RESULT tolist8_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))

t0 = time.time()
for _ in range(100):
    torch.npu.synchronize()
print("RESULT sync_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))

print("RESULT TASK_QUEUE=%s" % os.environ.get("TASK_QUEUE_ENABLE"))
