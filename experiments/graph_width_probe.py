"""Per-shape replay cost of the NPU-graph path, and whether max_cache_len matters.

Answers two questions for the speculative path:
  1. is the verify-width penalty (S=K+1 vs S=1) linear in S, flat, or something else?
  2. does the attention window (max_cache_len) contribute, i.e. is shortening the
     mask buffer worth anything?

Run: PYTHONPATH=src python experiments/graph_width_probe.py <model> <max_cache_len> <maxS>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specdec.npu_runner import NpuGraphStepper  # noqa: E402

MODEL = sys.argv[1]
MAXLEN = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
MAXS = int(sys.argv[3]) if len(sys.argv) > 3 else 11
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 20

dev = torch.device("npu:0")
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, attn_implementation="eager"
).to(dev).eval()

t0 = time.time()
stepper = NpuGraphStepper(
    model, device=dev, max_cache_len=MAXLEN, enable_compile=True, compile_shapes=tuple(range(1, MAXS + 1))
)
print("capture_time_s=%.1f shapes=%s max_cache_len=%d" % (time.time() - t0, sorted(stepper._compiled_fns), MAXLEN), flush=True)

name = Path(MODEL).name
for S in range(1, MAXS + 1):
    inp = torch.zeros((1, S), dtype=torch.long, device=dev)
    # warm the replay path
    for _ in range(3):
        stepper.reset()
        stepper.forward(inp)
    torch.npu.synchronize()

    stepper.reset()
    t0 = time.time()
    for _ in range(REPS):
        stepper.forward(inp)
        stepper.cache_len = 0          # keep the write offset fixed for a clean timing
    torch.npu.synchronize()
    full = (time.time() - t0) / REPS * 1e3

    # replay only (no mask refresh / copy bookkeeping) to separate device vs host parts
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(REPS):
        stepper._graphs[S].replay()
    torch.npu.synchronize()
    only = (time.time() - t0) / REPS * 1e3

    # mask refresh only
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(REPS):
        stepper._refresh_mask(S, 0)
    torch.npu.synchronize()
    maskms = (time.time() - t0) / REPS * 1e3

    print("RESULT %-24s S=%2d replay_only=%7.2f ms  +mask=%5.2f  full=%7.2f ms" % (name, S, only, maskms, full), flush=True)
