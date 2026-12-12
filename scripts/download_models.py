#!/usr/bin/env python3
"""Download target and draft LLM checkpoints from ModelScope to shared storage."""

from __future__ import annotations

import argparse
from pathlib import Path
from modelscope import snapshot_download

DEFAULT_MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qwen models for speculative decoding.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/cpfs01/cuidi/ckpts/specdec"),
        help="Target root directory for downloaded checkpoints.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="ModelScope repo IDs to download.",
    )
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    for repo_id in args.models:
        short_name = repo_id.split("/")[-1]
        local_dir = args.root / short_name
        print(f"=== Downloading {repo_id} -> {local_dir} ===", flush=True)
        snapshot_download(
            model_id=repo_id,
            local_dir=str(local_dir),
            ignore_file_pattern=[r".*\.gguf$", r".*\.bin$"],
        )
        print(f"=== Completed {short_name} ===", flush=True)


if __name__ == "__main__":
    main()
