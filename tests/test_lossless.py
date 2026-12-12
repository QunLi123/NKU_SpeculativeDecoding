"""Rigorous unit tests for KV-cache rollback, greedy exact match, and sampling distribution losslessness."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec import (  # noqa: E402
    PromptLookupDrafter,
    SmallModelDrafter,
    SpeculativeDecoder,
    StaticModelStepper,
    VanillaDecoder,
    create_kv_cache,
    crop_kv_cache,
    get_cache_seq_length,
)


def _build_tiny_qwen(vocab_size: int = 64, hidden_size: int = 32, seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


class _MarkovToyLM:
    """Exact tabular Markov causal LM over a small vocabulary for analytical KL verification."""

    def __init__(self, table: torch.Tensor, vocab_size: int) -> None:
        # table: [V, V] log-probabilities or raw logits conditioned on previous token
        self.table = table.to(torch.float32)
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self._dummy_param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def parameters(self):
        yield self._dummy_param

    def __call__(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        # Record token positions in a simple tuple KV-cache so cache length invariants are tested too!
        seq_len = input_ids.shape[1]
        prev_len = get_cache_seq_length(past_key_values)
        new_total = prev_len + seq_len
        dummy_kv = (
            (
                torch.zeros((1, 1, new_total, 1), dtype=torch.float32),
                torch.zeros((1, 1, new_total, 1), dtype=torch.float32),
            ),
        )
        # Each token t predicts distribution self.table[t % V]
        logits = self.table[input_ids % self.table.shape[0]]  # [B, S, V]
        return SimpleNamespace(logits=logits, past_key_values=dummy_kv)


class TestSpeculativeLossless(unittest.TestCase):
    def test_dynamic_cache_crop_and_rope_consistency(self) -> None:
        """Cropping DynamicCache on a real RoPE+GQA Qwen2 model must match fresh full forward logits."""
        model = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=7)
        cache = create_kv_cache()

        seq_full = torch.tensor([[5, 11, 19, 23, 31, 42]], dtype=torch.long)
        out_full = model(input_ids=seq_full, past_key_values=cache, use_cache=True)
        self.assertEqual(get_cache_seq_length(out_full.past_key_values), 6)

        # Roll back cache from 6 -> 3 tokens ([5, 11, 19]), then feed alternate suffix [7, 8]
        cropped = crop_kv_cache(out_full.past_key_values, 3)
        self.assertEqual(get_cache_seq_length(cropped), 3)

        out_resumed = model(
            input_ids=torch.tensor([[7, 8]], dtype=torch.long),
            past_key_values=cropped,
            use_cache=True,
        )
        out_reference = model(
            input_ids=torch.tensor([[5, 11, 19, 7, 8]], dtype=torch.long),
            use_cache=False,
        )
        max_diff = float((out_resumed.logits - out_reference.logits[:, -2:, :]).abs().max().item())
        self.assertLess(max_diff, 1e-5)

    def test_greedy_exact_token_parity_across_k_and_drafters(self) -> None:
        """Greedy speculative decoding must match vanilla token-for-token across all K and drafters."""
        target = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=101)
        draft_same = _build_tiny_qwen(vocab_size=64, hidden_size=16, seed=202)
        # Deliberately force a high-acceptance draft by sharing weights with mild perturbation
        draft_close = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=101)
        with torch.no_grad():
            draft_close.lm_head.weight.add_(0.15 * torch.randn_like(draft_close.lm_head.weight))

        prompts = [
            [3, 9, 14, 21, 9, 14, 28, 33],
            [10, 11, 12, 13, 10, 11, 12],
            [4, 5, 6],
        ]
        vanilla = VanillaDecoder(target_model=target, tokenizer=None)

        for prompt in prompts:
            for max_tokens in (1, 7, 25, 40):
                ref = vanilla.generate(prompt, max_new_tokens=max_tokens, temperature=0.0, stop_on_eos=True)

                for k in (0, 1, 2, 4, 7):
                    for drafter in (
                        SmallModelDrafter(draft_same),
                        SmallModelDrafter(draft_close),
                        PromptLookupDrafter(max_ngram=4, min_ngram=2),
                    ):
                        spec = SpeculativeDecoder(target_model=target, drafter=drafter, tokenizer=None)
                        out = spec.generate(
                            prompt,
                            max_new_tokens=max_tokens,
                            k=k,
                            temperature=0.0,
                            stop_on_eos=True,
                        )
                        self.assertEqual(
                            out.output_ids,
                            ref.output_ids,
                            msg=f"Mismatch for drafter={drafter.name}, k={k}, max_tokens={max_tokens}",
                        )
                        self.assertLessEqual(len(out.output_ids), max_tokens)

    def test_static_cache_stepper_exact_parity(self) -> None:
        """O(1)-rollback StaticModelStepper must produce bit-identical tokens to DynamicCache."""
        target = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=303)
        draft_close = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=303)
        with torch.no_grad():
            draft_close.lm_head.weight.add_(0.12 * torch.randn_like(draft_close.lm_head.weight))

        vanilla_dyn = VanillaDecoder(target, tokenizer=None, use_static_cache=False)
        shared_stepper = StaticModelStepper(target, device=torch.device("cpu"), max_cache_len=256)
        vanilla_static = VanillaDecoder(target, tokenizer=None, stepper=shared_stepper)

        spec_static_lm = SpeculativeDecoder(
            target,
            SmallModelDrafter(draft_close, use_static_cache=True, max_cache_len=256),
            stepper=shared_stepper,
        )
        spec_static_lu = SpeculativeDecoder(
            target,
            PromptLookupDrafter(max_ngram=4, min_ngram=2),
            stepper=shared_stepper,
        )

        for prompt in ([3, 8, 12, 3, 8, 12, 19], [5, 6, 7, 8]):
            ref_dyn = vanilla_dyn.generate(prompt, max_new_tokens=30, temperature=0.0)
            ref_sta = vanilla_static.generate(prompt, max_new_tokens=30, temperature=0.0)
            self.assertEqual(ref_sta.output_ids, ref_dyn.output_ids)

            for k in (1, 3, 5):
                out_lm = spec_static_lm.generate(prompt, max_new_tokens=30, k=k, temperature=0.0)
                out_lu = spec_static_lu.generate(prompt, max_new_tokens=30, k=k, temperature=0.0)
                self.assertEqual(out_lm.output_ids, ref_dyn.output_ids)
                self.assertEqual(out_lu.output_ids, ref_dyn.output_ids)

    def test_vocab_padding_mismatch_alignment(self) -> None:
        """Handles padded vocab differences (e.g. Qwen2.5-0.5B 151936 vs Qwen2.5-7B 152064)."""
        target = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=11)
        draft_smaller_v = _build_tiny_qwen(vocab_size=48, hidden_size=16, seed=22)
        draft_larger_v = _build_tiny_qwen(vocab_size=80, hidden_size=16, seed=33)

        prompt = [4, 8, 15, 16, 23, 42]
        vanilla = VanillaDecoder(target_model=target, tokenizer=None)
        ref = vanilla.generate(prompt, max_new_tokens=20, temperature=0.0, stop_on_eos=False)

        for draft in (draft_smaller_v, draft_larger_v):
            spec_greedy = SpeculativeDecoder(target, SmallModelDrafter(draft))
            out_g = spec_greedy.generate(prompt, max_new_tokens=20, k=4, temperature=0.0, stop_on_eos=False)
            self.assertEqual(out_g.output_ids, ref.output_ids)

            # Also verify sampling runs cleanly without shape errors and stays in [0, V_target)
            out_s = spec_greedy.generate(
                prompt, max_new_tokens=20, k=4, temperature=0.9, top_p=0.9, stop_on_eos=False, seed=123
            )
            self.assertEqual(len(out_s.output_ids), 20)
            self.assertTrue(all(0 <= t < 64 for t in out_s.output_ids))

    def test_sampling_distribution_losslessness_monte_carlo(self) -> None:
        """Monte Carlo joint 2-token distribution test: KL(P_spec || P_target) -> 0."""
        vocab_size = 5
        torch.manual_seed(999)
        target_logits = torch.tensor(
            [
                [2.1, 0.5, -0.8, 1.3, -0.2],
                [-0.5, 1.8, 0.9, -1.1, 0.4],
                [0.2, -0.7, 2.4, 0.6, -0.3],
                [1.0, 1.1, -0.4, -0.9, 1.7],
                [-1.2, 0.3, 0.8, 2.0, 0.1],
            ],
            dtype=torch.float32,
        )
        # Adversarially skewed draft distribution (very different peaks from target!)
        draft_logits = torch.tensor(
            [
                [-1.0, 2.5, 1.2, -0.5, 0.8],
                [2.2, -0.9, 0.1, 1.5, -0.4],
                [-0.8, 1.9, -1.2, 0.4, 2.0],
                [0.1, -1.5, 2.6, 1.0, -0.7],
                [1.7, 1.4, -0.6, -1.3, 0.9],
            ],
            dtype=torch.float32,
        )

        temperature = 1.1
        p_trans = torch.softmax(target_logits / temperature, dim=-1)

        prompt = [0, 1, 2, 0, 1]  # ends with token 1; also permits prompt-lookup matches!
        # Analytical joint distribution of (y_1, y_2) given prompt ending with token 1:
        p_joint = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
        for y1 in range(vocab_size):
            for y2 in range(vocab_size):
                p_joint[y1, y2] = float(p_trans[1, y1].item()) * float(p_trans[y1, y2].item())

        target_lm = _MarkovToyLM(target_logits, vocab_size=vocab_size)
        draft_lm = _MarkovToyLM(draft_logits, vocab_size=vocab_size)

        num_trials = 12000
        for drafter_idx, drafter in enumerate(
            [
                SmallModelDrafter(draft_lm),
                PromptLookupDrafter(max_ngram=3, min_ngram=2),
            ]
        ):
            spec = SpeculativeDecoder(target_model=target_lm, drafter=drafter, tokenizer=None)
            counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
            for trial in range(num_trials):
                out = spec.generate(
                    prompt_ids=prompt,
                    max_new_tokens=2,
                    k=2,
                    temperature=temperature,
                    stop_on_eos=False,
                    seed=100000 * (drafter_idx + 1) + trial,
                )
                counts[out.output_ids[0], out.output_ids[1]] += 1.0

            emp = counts / num_trials
            kl_div = 0.0
            for y1 in range(vocab_size):
                for y2 in range(vocab_size):
                    e_val = float(emp[y1, y2].item())
                    p_val = float(p_joint[y1, y2].item())
                    if e_val > 0.0:
                        kl_div += e_val * math.log(e_val / p_val)

            tv_dist = 0.5 * float((emp - p_joint).abs().sum().item())
            self.assertLess(
                kl_div,
                0.005,
                msg=f"KL divergence too high ({kl_div:.6f}) for drafter={drafter.name}",
            )
            self.assertLess(
                tv_dist,
                0.03,
                msg=f"Total variation distance too high ({tv_dist:.6f}) for drafter={drafter.name}",
            )


if __name__ == "__main__":
    unittest.main()
