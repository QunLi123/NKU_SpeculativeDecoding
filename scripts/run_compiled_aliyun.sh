#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

PY=/cpfs01/cuidi/envs/specdec_env/bin/python
REPO=/cpfs01/cuidi/NKU_SpeculativeDecoding
cd "$REPO"

if [ -f results/main_table.json ] && [ ! -f results/eager_dynamic_cache_main.json ]; then
    cp results/main_table.json results/eager_dynamic_cache_main.json
    echo "Archived Eager DynamicCache 30-prompt results -> results/eager_dynamic_cache_main.json"
fi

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
    if free_mib >= 36000:
        candidates.append((pwr_w, -free_mib, idx))
candidates.sort()
print(f"cuda:{candidates[0][2]}")
PY
)
echo "Selected device: $BEST_GPU"

"$PY" -m pytest tests -v

"$PY" experiments/run_compiled_benchmark.py \
    --ckpt-root /cpfs01/cuidi/ckpts/specdec \
    --device "$BEST_GPU" \
    --max-new-tokens 192 \
    --max-cache-len 1536 \
    --ablation-prompts-per-domain 4

"$PY" experiments/plot_results.py --results-dir results

ls -lh results results/figures
