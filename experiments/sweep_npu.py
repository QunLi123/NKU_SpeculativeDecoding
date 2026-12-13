import argparse, json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specdec.baseline import VanillaDecoder
from specdec.drafters import PromptLookupDrafter, SmallModelDrafter
from specdec.speculative import SpeculativeDecoder
from specdec.utils import format_chat_prompt, synchronize_device

ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True)
ap.add_argument("--draft", required=True)
ap.add_argument("--per-domain", type=int, default=2)
ap.add_argument("--max-new-tokens", type=int, default=64)
ap.add_argument("--configs", default="vanilla,lookup:5,lookup:8,lookup:10,small:2,small:3")
ap.add_argument("--attn", default="sdpa")
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = torch.device("npu:0")
dt = torch.bfloat16
tok = AutoTokenizer.from_pretrained(a.target)
target = AutoModelForCausalLM.from_pretrained(a.target, dtype=dt, attn_implementation=a.attn).to(dev).eval()
draft = AutoModelForCausalLM.from_pretrained(a.draft, dtype=dt, attn_implementation=a.attn).to(dev).eval()

prompts = json.loads((ROOT / "data" / "eval_prompts.json").read_text(encoding="utf-8"))
subset = []
for dom in ("writing", "code", "summarization"):
    subset.extend([p for p in prompts if p["domain"] == dom][: a.per_domain])
enc = {p["id"]: tok.encode(format_chat_prompt(tok, p["prompt"]), add_special_tokens=False) for p in subset}

res = {}
for cfg in [c.strip() for c in a.configs.split(",")]:
    name, _, kk = cfg.partition(":")
    k = int(kk) if kk else 5
    if name == "vanilla":
        dec = VanillaDecoder(target, tok, device=dev)
    elif name == "lookup":
        dec = SpeculativeDecoder(target, PromptLookupDrafter(4, 2), tok, device=dev)
    else:
        dec = SpeculativeDecoder(target, SmallModelDrafter(draft, device=dev), tok, device=dev)
    rows = []
    for p in subset:
        t0 = time.perf_counter()
        out = dec.generate(enc[p["id"]], max_new_tokens=a.max_new_tokens,
                           temperature=0.0) if name == "vanilla" else \
              dec.generate(enc[p["id"]], max_new_tokens=a.max_new_tokens, k=k, temperature=0.0)
        synchronize_device(dev)
        wall = time.perf_counter() - t0
        rows.append({"id": p["id"], "domain": p["domain"], "tok_s": out.num_generated_tokens / wall,
                     "n": out.num_generated_tokens, "ttft_ms": out.ttft_sec * 1e3,
                     "acc": getattr(out, "acceptance_rate", None),
                     "tpp": getattr(out, "tokens_per_target_pass", None),
                     "ids": out.output_ids})
    tot_tok = sum(r["n"] for r in rows)
    tot_sec = sum(r["n"] / r["tok_s"] for r in rows)
    agg = tot_tok / tot_sec
    res[cfg] = {"agg": agg, "mean": sum(r["tok_s"] for r in rows) / len(rows),
                "ttft": sum(r["ttft_ms"] for r in rows) / len(rows),
                "acc": (sum(r["acc"] for r in rows) / len(rows)) if rows[0]["acc"] is not None else None,
                "tpp": (sum(r["tpp"] for r in rows) / len(rows)) if rows[0]["tpp"] is not None else None,
                "by_domain": {d: sum(r["tok_s"] for r in rows if r["domain"] == d) / max(1, sum(1 for r in rows if r["domain"] == d)) for d in ("writing","code","summarization")},
                "rows": rows}
    print("RESULT %-12s agg=%6.2f mean=%6.2f ttft=%6.1f acc=%s tpp=%s" % (
        cfg, agg, res[cfg]["mean"], res[cfg]["ttft"],
        ("%.3f" % res[cfg]["acc"]) if res[cfg]["acc"] is not None else "-",
        ("%.2f" % res[cfg]["tpp"]) if res[cfg]["tpp"] is not None else "-"), flush=True)

ref = {r["id"]: r["ids"] for r in res.get("vanilla", {}).get("rows", [])}
for k2, v in res.items():
    if ref:
        v["match"] = sum(1 for r in v["rows"] if r["ids"] == ref.get(r["id"]))
    print("SPEEDUP %-12s %.2fx  match=%s" % (k2, v["agg"] / res["vanilla"]["agg"], v.get("match")), flush=True)
Path(a.out).write_text(json.dumps(res, indent=2))
