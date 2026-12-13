"""Bisect which part of a HuggingFace Qwen2 forward breaks Ascend graph capture.

Each test runs in its own process (`python graph_bisect.py <case>`) because a failed
capture leaves the ACL capture state dirty and would poison the next attempt.

Cases: embed | lm_head | layer_eager | layer_sdpa | block | full | full_nomask
"""

from __future__ import annotations

import os
import sys

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import StaticCache

MODEL = "/data/home/models/Qwen2.5-0.5B-Instruct"
CASE = sys.argv[1]

dev = torch.device("npu")
impl = "sdpa" if CASE.endswith("_sdpa") else "eager"
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=impl).to(dev).eval()
H = m.config.hidden_size
V = m.config.vocab_size

ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
h = torch.zeros((1, 1, H), dtype=torch.bfloat16, device=dev)
pos = torch.zeros((1,), dtype=torch.long, device=dev)


def make_cache(max_len: int = 256) -> StaticCache:
    c = StaticCache(
        config=m.config, max_batch_size=1, max_cache_len=max_len, device=dev, dtype=torch.bfloat16
    )
    with torch.inference_mode():
        _ = m(input_ids=ids, past_key_values=c, cache_position=pos, use_cache=True)
        c.reset()
    return c


def fn_embed():
    return m.model.embed_tokens(ids)


def fn_lm_head():
    return m.lm_head(h)


def fn_layer():
    layer = m.model.layers[0]
    cache = make_cache()
    pos_2d = pos.unsqueeze(0)
    pe = m.model.rotary_emb(h, pos_2d)
    return layer(
        hidden_states=h,
        attention_mask=None,
        position_ids=pos_2d,
        past_key_values=cache,
        use_cache=True,
        cache_position=pos,
        position_embeddings=pe,
    )


def fn_block():
    """embed -> first 2 layers -> norm (no lm_head), with a shared StaticCache."""
    cache = make_cache()
    pos_2d = pos.unsqueeze(0)
    pe = m.model.rotary_emb(h, pos_2d)

    def run():
        x = m.model.embed_tokens(ids)
        for layer in m.model.layers[:2]:
            x = layer(
                hidden_states=x,
                attention_mask=None,
                position_ids=pos_2d,
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_embeddings=pe,
            )
        return m.model.norm(x)

    return run()


def fn_body():
    cache = make_cache(max_len=512)
    return m.model(input_ids=ids, past_key_values=cache, cache_position=pos, use_cache=True).last_hidden_state


def fn_full():
    cache = make_cache(max_len=512)
    return m(input_ids=ids, past_key_values=cache, cache_position=pos, use_cache=True).logits


def fn_full_nomask():
    return m(input_ids=ids, use_cache=False).logits


def fn_norm():
    return m.model.layers[0].input_layernorm(h)


def fn_mlp():
    return m.model.layers[0].mlp(h)


def fn_attn_nocache():
    layer = m.model.layers[0]
    pos_2d = pos.unsqueeze(0)
    pe = m.model.rotary_emb(h, pos_2d)
    return layer.self_attn(
        hidden_states=h,
        position_embeddings=pe,
        attention_mask=None,
        past_key_values=None,
        cache_position=pos,
        use_cache=False,
    )


def fn_attn_cache():
    layer = m.model.layers[0]
    cache = make_cache()
    pos_2d = pos.unsqueeze(0)
    pe = m.model.rotary_emb(h, pos_2d)
    return layer.self_attn(
        hidden_states=h,
        position_embeddings=pe,
        attention_mask=None,
        past_key_values=cache,
        cache_position=pos,
        use_cache=True,
    )


FN = {
    "embed": fn_embed,
    "lm_head": fn_lm_head,
    "layer_eager": fn_layer,
    "layer_sdpa": fn_layer,
    "block": fn_block,
    "norm": fn_norm,
    "mlp": fn_mlp,
    "attn_nocache": fn_attn_nocache,
    "attn_cache": fn_attn_cache,
    "body": fn_body,
    "full": fn_full,
    "full_nomask": fn_full_nomask,
}[CASE]

with torch.inference_mode():
    for _ in range(3):
        FN()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    mode = os.environ.get("CAPTURE_MODE", "strict")
    kw = {} if mode == "strict" else {"capture_error_mode": mode}
    try:
        with torch.npu.graph(g, **kw):
            out = FN()
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        print("OK   %s (mode=%s)" % (CASE, mode), flush=True)
    except RuntimeError as exc:
        msg = str(exc).splitlines()[0]
        print("FAIL %s (mode=%s) :: %s" % (CASE, mode, msg[:150]), flush=True)
