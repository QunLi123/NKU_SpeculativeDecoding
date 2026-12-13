"""Can a hand-written Qwen2 decode step (bypassing Qwen2Model.forward / create_causal_mask)
be captured into an NPU Graph?

Hypothesis: the only non-capturable part of the HF forward is the on-the-fly causal-mask
construction (`create_causal_mask` -> `torch.tensor`/`.to(device)` = host->device copy).
Everything else (embed, norm, mlp, attention with StaticCache, index_copy_, lm_head) captures.
So: pre-build a static 4-D mask buffer, refresh it *outside* the graph, and capture
embed -> layers -> norm -> lm_head.
"""

from __future__ import annotations

import sys
import time

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import StaticCache

MODEL = "/data/home/models/Qwen2.5-0.5B-Instruct"
S = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MAXLEN = 256

dev = torch.device("npu")
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
cfg = m.config
MIN = torch.finfo(torch.bfloat16).min

cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=MAXLEN, device=dev, dtype=torch.bfloat16)
ids = torch.zeros((1, S), dtype=torch.long, device=dev)
pos = torch.zeros((S,), dtype=torch.long, device=dev)
mask = torch.zeros((1, 1, S, MAXLEN), dtype=torch.bfloat16, device=dev)


def refresh_mask(p: int, s: int) -> None:
    """mask[0,0,i,j] = 0 if j <= p+i else -inf  (j indexes the static cache)."""
    for i in range(s):
        mask[0, 0, i, : p + i + 1] = 0.0
        mask[0, 0, i, p + i + 1 :] = MIN


def step() -> torch.Tensor:
    x = m.model.embed_tokens(ids)
    pe = m.model.rotary_emb(x, pos.unsqueeze(0))
    for layer in m.model.layers:
        out = layer(
            hidden_states=x,
            attention_mask=mask,
            position_ids=None,
            past_key_values=cache,
            use_cache=True,
            cache_position=pos,
            position_embeddings=pe,
        )
        x = out[0] if isinstance(out, tuple) else out
    x = m.model.norm(x)
    return m.lm_head(x)


with torch.inference_mode():
    # warmup (also materializes the StaticCache buffers)
    for i in range(3):
        cache.reset()
        refresh_mask(0, S)
        step()
    torch.npu.synchronize()
    print("warmup ok", flush=True)

    g = torch.npu.NPUGraph()
    try:
        cache.reset()
        refresh_mask(0, S)
        with torch.npu.graph(g):
            logits = step()
        torch.npu.synchronize()
        print("CAPTURE OK S=%d logits%s" % (S, tuple(logits.shape)), flush=True)
    except RuntimeError as exc:
        print("CAPTURE FAIL S=%d :: %s" % (S, str(exc).splitlines()[0][:140]), flush=True)
        raise SystemExit(0)

    # replay at a different cursor and check the mask refresh path
    cache.reset()
    refresh_mask(0, S)
    g.replay()
    torch.npu.synchronize()
    ref = logits.clone()

    t0 = time.time()
    for rep in range(20):
        cache.reset()
        refresh_mask(0, S)
        g.replay()
        torch.npu.synchronize()
    print("replay %.3f ms/step (includes cache.reset+mask refresh)" % ((time.time() - t0) / 20 * 1e3), flush=True)

    t0 = time.time()
    for rep in range(20):
        g.replay()
    torch.npu.synchronize()
    print("replay_only %.3f ms/step" % ((time.time() - t0) / 20 * 1e3), flush=True)

    print("deterministic:", bool(torch.equal(ref, logits)), flush=True)
