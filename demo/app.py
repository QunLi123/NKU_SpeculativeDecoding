#!/usr/bin/env python3
"""Interactive FastAPI + SSE Streaming Web Demo for Lossless Speculative Decoding."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec import (  # noqa: E402
    GenerationOutput,
    PromptLookupDrafter,
    SmallModelDrafter,
    SpeculativeDecoder,
    StaticModelStepper,
    StepTrace,
    VanillaDecoder,
    format_chat_prompt,
    load_model_and_tokenizer,
    resolve_device,
    resolve_dtype,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROMPTS_PATH = ROOT / "data" / "eval_prompts.json"

try:
    from pydantic import BaseModel, Field

    class StreamRequest(BaseModel):
        prompt: str = Field(..., min_length=1)
        mode: str = Field("speculative_small_lm", pattern="^(vanilla|speculative_small_lm|speculative_lookup)$")
        k: int = Field(5, ge=1, le=12)
        max_new_tokens: int = Field(160, ge=8, le=512)
        temperature: float = Field(0.0, ge=0.0, le=2.0)
        top_p: float = Field(0.9, gt=0.0, le=1.0)
        seed: int = Field(42)

except ImportError:  # pragma: no cover
    StreamRequest = Any  # type: ignore[misc,assignment]


class DemoEngineState:
    """Thread-safe holder for loaded Target/Draft models and decoders."""

    def __init__(
        self,
        target_model: Any,
        draft_model: Any | None,
        tokenizer: Any,
        device: torch.device,
        target_name: str,
        draft_name: str | None,
        compile_cuda_graph: bool = False,
        max_cache_len: int = 2048,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.device = device
        self.target_name = target_name
        self.draft_name = draft_name
        self.lock = threading.Lock()

        use_compiled = bool(compile_cuda_graph and device.type == "cuda")
        shared_stepper = (
            StaticModelStepper(
                target_model,
                device=device,
                max_cache_len=max_cache_len,
                enable_compile=True,
                compile_shapes=(1, 6),
            )
            if use_compiled
            else None
        )

        self.vanilla = VanillaDecoder(
            target_model=target_model,
            tokenizer=tokenizer,
            device=device,
            stepper=shared_stepper,
            compile_model=use_compiled,
        )
        self.lookup_decoder = SpeculativeDecoder(
            target_model=target_model,
            drafter=PromptLookupDrafter(max_ngram=4, min_ngram=2),
            tokenizer=tokenizer,
            device=device,
            stepper=shared_stepper,
            compile_model=use_compiled,
        )
        self.small_lm_decoder = (
            SpeculativeDecoder(
                target_model=target_model,
                drafter=SmallModelDrafter(
                    draft_model=draft_model,
                    device=device,
                    use_static_cache=use_compiled,
                    compile_model=use_compiled,
                    max_cache_len=max_cache_len,
                ),
                tokenizer=tokenizer,
                device=device,
                stepper=shared_stepper,
                compile_model=use_compiled,
            )
            if draft_model is not None
            else None
        )

    def decode_single_token(self, tok_id: int) -> str:
        if self.tokenizer is None:
            return f"[{tok_id}]"
        if tok_id in self.vanilla.eos_token_ids:
            return ""
        return str(self.tokenizer.decode([tok_id], skip_special_tokens=False))


def create_app(state: DemoEngineState) -> Any:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, StreamingResponse

    app = FastAPI(title="NKU Lossless Speculative Decoding Demo")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        presets: list[dict[str, str]] = []
        if PROMPTS_PATH.exists():
            raw = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
            for dom in ("writing", "code", "summarization"):
                for item in [p for p in raw if p["domain"] == dom][:2]:
                    presets.append(item)

        gpu_label = (
            torch.cuda.get_device_name(state.device)
            if state.device.type == "cuda"
            else str(state.device)
        )
        return {
            "target_model": state.target_name,
            "draft_model": state.draft_name,
            "has_small_lm": state.small_lm_decoder is not None,
            "device": str(state.device),
            "accelerator": gpu_label,
            "presets": presets,
        }

    @app.post("/api/stream")
    def stream_generation(req: StreamRequest) -> StreamingResponse:
        if req.mode == "speculative_small_lm" and state.small_lm_decoder is None:
            raise HTTPException(status_code=400, detail="No small draft LM loaded; choose Prompt Lookup or pass --draft.")

        if state.tokenizer is not None:
            formatted = format_chat_prompt(state.tokenizer, req.prompt, enable_thinking=False)
            prompt_ids = state.tokenizer.encode(formatted, add_special_tokens=False)
        else:
            prompt_ids = [ord(c) % 60 + 1 for c in req.prompt[:32]]

        def event_generator():
            with state.lock:
                if req.mode == "vanilla":
                    iterator = state.vanilla.generate_stream(
                        prompt_ids=prompt_ids,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        seed=req.seed,
                    )
                elif req.mode == "speculative_lookup":
                    iterator = state.lookup_decoder.generate_stream(
                        prompt_ids=prompt_ids,
                        max_new_tokens=req.max_new_tokens,
                        k=req.k,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        seed=req.seed,
                    )
                else:
                    assert state.small_lm_decoder is not None
                    iterator = state.small_lm_decoder.generate_stream(
                        prompt_ids=prompt_ids,
                        max_new_tokens=req.max_new_tokens,
                        k=req.k,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        seed=req.seed,
                    )

                emitted_so_far = 0
                drafted_so_far = 0
                accepted_so_far = 0
                elapsed_so_far = 0.0

                for item in iterator:
                    if isinstance(item, StepTrace):
                        elapsed_so_far += item.step_latency_sec
                        drafted_so_far += len(item.draft_tokens)
                        accepted_so_far += len(item.accepted_tokens)

                        tokens_payload: list[dict[str, Any]] = []
                        if req.mode == "vanilla":
                            txt = state.decode_single_token(item.final_token)
                            tokens_payload.append(
                                {"id": item.final_token, "text": txt, "kind": "vanilla", "rejected_text": ""}
                            )
                            emitted_so_far += 1
                        else:
                            for acc_id in item.accepted_tokens:
                                tokens_payload.append(
                                    {
                                        "id": acc_id,
                                        "text": state.decode_single_token(acc_id),
                                        "kind": "accepted",
                                        "rejected_text": "",
                                    }
                                )
                            rej_txt = ""
                            if not item.all_drafts_accepted and len(item.accepted_tokens) < len(item.draft_tokens):
                                rej_id = item.draft_tokens[len(item.accepted_tokens)]
                                rej_txt = state.decode_single_token(rej_id)
                            final_kind = "bonus" if item.all_drafts_accepted else "corrected"
                            tokens_payload.append(
                                {
                                    "id": item.final_token,
                                    "text": state.decode_single_token(item.final_token),
                                    "kind": final_kind,
                                    "rejected_text": rej_txt,
                                }
                            )
                            emitted_so_far += len(item.accepted_tokens) + 1

                        payload = {
                            "type": "step",
                            "step_idx": item.step_idx,
                            "tokens": tokens_payload,
                            "live_tokens": emitted_so_far,
                            "live_tps": round(emitted_so_far / max(elapsed_so_far, 1e-6), 2),
                            "live_acceptance_rate": round(accepted_so_far / max(drafted_so_far, 1), 4),
                            "target_passes": item.step_idx + 1,
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    elif isinstance(item, GenerationOutput):
                        done_payload = {
                            "type": "done",
                            "method": item.method,
                            "output_ids": item.output_ids,
                            "num_tokens": item.num_generated_tokens,
                            "elapsed_sec": round(item.elapsed_sec, 4),
                            "ttft_ms": round(item.ttft_sec * 1000.0, 2),
                            "tokens_per_sec": round(item.tokens_per_sec, 2),
                            "target_passes": item.target_forward_passes,
                            "draft_passes": item.draft_forward_passes,
                            "acceptance_rate": round(item.acceptance_rate, 4),
                            "tokens_per_target_pass": round(item.tokens_per_target_pass, 3),
                        }
                        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Speculative Decoding Interactive Web Demo")
    parser.add_argument("--target", default="/cpfs01/cuidi/ckpts/specdec/Qwen3-8B", help="Target model path/ID")
    parser.add_argument("--draft", default="/cpfs01/cuidi/ckpts/specdec/Qwen3-0.6B", help="Draft model path/ID")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-compile", action="store_true", help="Disable StaticCache + CUDA Graph compilation on CUDA")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    dt = resolve_dtype(args.dtype, dev)
    print(f"[Demo] Loading Target={args.target} on {dev} ({dt})...", flush=True)
    target_model, tokenizer, dev = load_model_and_tokenizer(args.target, device=dev, dtype=dt)

    draft_model = None
    if args.draft and args.draft.lower() != "none":
        print(f"[Demo] Loading Draft={args.draft} on {dev} ({dt})...", flush=True)
        draft_model = AutoModelForCausalLM.from_pretrained(
            args.draft, torch_dtype=dt, trust_remote_code=True
        ).to(dev).eval()

    use_compile = (dev.type == "cuda") and (not args.no_compile)
    state = DemoEngineState(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        device=dev,
        target_name=Path(args.target).name,
        draft_name=Path(args.draft).name if draft_model is not None else None,
        compile_cuda_graph=use_compile,
    )
    if use_compile:
        print("[Demo] Capturing fixed-shape CUDA Graphs at startup...", flush=True)
        warm = [1, 2, 3, 4, 5, 6, 7, 8]
        _ = state.vanilla.generate(warm, max_new_tokens=12, temperature=0.0, stop_on_eos=False)
        if state.small_lm_decoder is not None:
            _ = state.small_lm_decoder.generate(warm, max_new_tokens=12, k=5, temperature=0.0, stop_on_eos=False)
        print("[Demo] CUDA Graphs ready!", flush=True)
    app = create_app(state)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
