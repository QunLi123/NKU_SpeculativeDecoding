#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

PY=/cpfs01/cuidi/envs/specdec_env/bin/python
REPO=/cpfs01/cuidi/NKU_SpeculativeDecoding
cd "$REPO"

echo "=== [1/4] Selecting cleanest GPU with >= 36 GiB free VRAM ==="
BEST_GPU=$("$PY" - <<'PY'
import subprocess

out = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,memory.free,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ],
    text=True,
)
candidates = []
for line in out.strip().splitlines():
    idx_s, free_s, pwr_s, util_s = [x.strip() for x in line.split(",")]
    idx = int(idx_s)
    free_mib = float(free_s)
    pwr_w = float(pwr_s) if pwr_s != "[N/A]" else 999.0
    util = float(util_s) if util_s != "[N/A]" else 100.0
    if free_mib >= 36000:
        # Sort primarily by lowest active power draw, then most free memory
        candidates.append((pwr_w, -free_mib, idx, util))

if not candidates:
    # Fallback to GPU with max free memory
    for line in out.strip().splitlines():
        idx_s, free_s, pwr_s, util_s = [x.strip() for x in line.split(",")]
        candidates.append((-float(free_s), 0.0, int(idx_s), 0.0))

candidates.sort()
best = candidates[0]
print(f"cuda:{best[2]}")
PY
)
echo "Selected device: $BEST_GPU"

echo "=== [2/4] Running unit tests + FastAPI endpoint verification on Aliyun ==="
"$PY" -m pytest tests -v

"$PY" - <<'PY'
import asyncio, json, sys
sys.path.insert(0, "src")
from demo.app import DemoEngineState, create_app
from tests.test_lossless import _build_tiny_qwen

t = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=3)
d = _build_tiny_qwen(vocab_size=64, hidden_size=16, seed=3)
st = DemoEngineState(t, d, None, next(t.parameters()).device, "tiny-t", "tiny-d")
app = create_app(st)

async def call_asgi(method: str, path: str, body: bytes = b""):
    sent = []
    req_delivered = False
    async def receive():
        nonlocal req_delivered
        if not req_delivered:
            req_delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()
    async def send(msg):
        sent.append(msg)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"host", b"localhost")],
    }
    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    chunks = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, chunks.decode("utf-8")

st_code, info_txt = asyncio.run(call_asgi("GET", "/api/info"))
assert st_code == 200 and json.loads(info_txt)["has_small_lm"] is True
for mode in ("vanilla", "speculative_small_lm", "speculative_lookup"):
    payload = json.dumps({"prompt": "test prompt", "mode": mode, "k": 3, "max_new_tokens": 12, "temperature": 0.0}).encode()
    code, body_txt = asyncio.run(call_asgi("POST", "/api/stream", payload))
    assert code == 200 and '"type": "done"' in body_txt, f"mode={mode} code={code} body={body_txt[:300]}"
print("FastAPI SSE streaming endpoints verified OK via ASGI!")
PY

echo "=== [3/4] Running full GPU benchmark & ablation suite on $BEST_GPU ==="
"$PY" experiments/run_suite.py \
    --ckpt-root /cpfs01/cuidi/ckpts/specdec \
    --device "$BEST_GPU" \
    --max-new-tokens 192 \
    --ablation-prompts-per-domain 4

echo "=== [4/4] Rendering ACL publication figures ==="
"$PY" experiments/plot_results.py --results-dir results

ls -lh results results/figures
