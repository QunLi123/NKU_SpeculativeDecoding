#!/usr/bin/env bash
set -euo pipefail

export UV_CACHE_DIR=/cpfs01/cuidi/.uvcache
export UV_HTTP_TIMEOUT=120
UV_BIN=/root/miniconda3/bin/uv
ENV_DIR=/cpfs01/cuidi/envs/specdec_env
BASE_PY=/cpfs01/cuidi/envs/isaac51/bin/python3.11

mkdir -p /cpfs01/cuidi/NKU_SpeculativeDecoding /cpfs01/cuidi/ckpts/specdec
if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$UV_BIN" venv "$ENV_DIR" --python "$BASE_PY"
fi

export VIRTUAL_ENV="$ENV_DIR"

"$UV_BIN" pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$UV_BIN" pip install --default-index https://mirrors.aliyun.com/pypi/simple/ \
    "transformers>=4.51.0,<5.0.0" \
    accelerate \
    safetensors \
    huggingface_hub \
    modelscope \
    sentencepiece \
    tiktoken \
    numpy \
    scipy \
    matplotlib \
    tqdm \
    pytest \
    fastapi \
    uvicorn

"$ENV_DIR/bin/python" -c "import torch, transformers, modelscope; print('READY:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'TF:', transformers.__version__)"
