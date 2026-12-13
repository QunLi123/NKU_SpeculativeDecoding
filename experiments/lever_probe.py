import os, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = sys.argv[1]
impls = sys.argv[2].split(",")
tok = AutoTokenizer.from_pretrained(p)
ids = tok("hello world " * 20, return_tensors="pt").input_ids.npu()

def bench(model, n=12):
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True); past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(3):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True); past = out.past_key_values
        torch.npu.synchronize(); t0 = time.time()
        for _ in range(n):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True); past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.npu.synchronize()
        return (time.time() - t0) / n * 1e3

for impl in impls:
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, attn_implementation=impl).to("npu").eval()
    print("RESULT step_ms(%s)=%.2f" % (impl, bench(m)), flush=True)
    del m; torch.npu.empty_cache()

x = torch.ones(1, device="npu"); t = torch.ones(8, device="npu")
torch.npu.synchronize()
t0 = time.time()
for _ in range(100): x.item()
print("RESULT item_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))
t0 = time.time()
for _ in range(100): t.tolist()
print("RESULT tolist8_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))
t0 = time.time()
for _ in range(100): torch.npu.synchronize()
print("RESULT sync_ms=%.3f" % ((time.time() - t0) / 100 * 1e3))
print("RESULT TASK_QUEUE=%s" % os.environ.get("TASK_QUEUE_ENABLE"))
