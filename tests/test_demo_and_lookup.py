"""Unit tests for PromptLookupDrafter edge cases and DemoEngineState streaming traces."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from demo.app import DemoEngineState  # noqa: E402
from specdec import PromptLookupDrafter, StepTrace  # noqa: E402
from tests.test_lossless import _build_tiny_qwen  # noqa: E402


class TestPromptLookupAndDemo(unittest.TestCase):
    def test_prompt_lookup_recency_and_ngram_fallback(self) -> None:
        drafter = PromptLookupDrafter(max_ngram=4, min_ngram=2)
        # Trailing 3-gram [7, 8, 9] appears twice: earlier followed by [10, 11], later followed by [20, 21, 22]
        seq = [1, 7, 8, 9, 10, 11, 5, 7, 8, 9, 20, 21, 22, 99, 7, 8, 9]
        prop = drafter.propose(seq, k=3)
        self.assertTrue(prop.is_point_mass)
        self.assertEqual(prop.forward_passes, 0)
        # Most recent match must win -> [20, 21, 22]
        self.assertEqual(prop.token_ids, [20, 21, 22])

        # EOS clipping inside prompt lookup
        prop_eos = drafter.propose(seq, k=4, eos_token_ids={21}, stop_on_eos=True)
        self.assertEqual(prop_eos.token_ids, [20, 21])

        # Graceful empty proposal when no >=2-gram match exists
        prop_none = drafter.propose([1, 2, 3, 4, 5], k=4)
        self.assertEqual(prop_none.token_ids, [])

    def test_demo_engine_state_decoders(self) -> None:
        target = _build_tiny_qwen(vocab_size=64, hidden_size=32, seed=5)
        draft = _build_tiny_qwen(vocab_size=64, hidden_size=16, seed=5)
        state = DemoEngineState(
            target_model=target,
            draft_model=draft,
            tokenizer=None,
            device=next(target.parameters()).device,
            target_name="tiny-target",
            draft_name="tiny-draft",
        )
        prompt = [4, 5, 6, 7, 4, 5]
        v_steps = [x for x in state.vanilla.generate_stream(prompt, max_new_tokens=8, stop_on_eos=False) if isinstance(x, StepTrace)]
        s_steps = [
            x
            for x in state.small_lm_decoder.generate_stream(prompt, max_new_tokens=8, k=3, stop_on_eos=False)  # type: ignore[union-attr]
            if isinstance(x, StepTrace)
        ]
        self.assertEqual(len(v_steps), 8)
        self.assertGreaterEqual(len(s_steps), 2)
        v_ids = [t for st in v_steps for t in st.emitted_tokens]
        s_ids = [t for st in s_steps for t in st.emitted_tokens]
        self.assertEqual(v_ids, s_ids)


if __name__ == "__main__":
    unittest.main()
