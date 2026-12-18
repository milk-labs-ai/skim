"""CPU-only selection tests with synthetic hypotheses and generation IDs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from milk_asr import policy, runtime
from milk_asr.model import Skim


class Processor:
    subsampling_factor = 8

    def _alignment_targets(self, text, language):
        assert language == "en"
        labels = text.split()
        return [], labels, sum(a == b for a, b in zip(labels, labels[1:]))


def chunk(text, frames=4, capped=False):
    return dict(text=text, frames=frames, capped=capped)


def first(*chunks, score=-0.2):
    return dict(
        text=" ".join(c["text"] for c in chunks),
        chunks=list(chunks),
        mean_logprob=score,
    )


class DecoderTests(unittest.TestCase):
    proc = Processor()

    def test_prompt_batch_padding_and_eos(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[3, 8]))
        inputs = dict(
            decoder_input_ids=torch.tensor([[3, 4]] * 3),
            attention_mask=torch.tensor(
                [[1] * 12 + [0] * 4, [1] * 8 + [0] * 8, [1] * 16]
            ),
        )
        seq = torch.tensor([[3, 4, 1, 3, 2], [3, 4, 7, 7, 7], [3, 4, 7, 7, 8]])
        chunks = runtime.chunk_info(
            self.proc,
            model,
            inputs,
            seq,
            torch.tensor([[0, 0], [0, 1], [1, 0]]),
            ["a", "b", "c"],
            2,
            3,
        )
        self.assertEqual(
            chunks, [[chunk("a", 2), chunk("b", 1, True)], [chunk("c", 2)]]
        )
        model.generation_config.eos_token_id = 3
        chunks = runtime.chunk_info(
            self.proc, model, inputs, seq, None, ["a", "b", "c"], 3, 3
        )
        self.assertEqual(chunks[-1], [chunk("c", 2, True)])

    def test_routing(self):
        self.assertFalse(policy.needs_beam(first(chunk("hi"), score=-0.079)))
        self.assertTrue(policy.needs_beam(first(chunk("hi"), score=-0.08)))
        self.assertTrue(policy.needs_beam(first(chunk(""), score=-0.01)))
        self.assertTrue(policy.needs_beam(first(chunk("hi", capped=True), score=-0.01)))
        self.assertEqual(
            policy.select(self.proc, first(chunk("hi"), score=-0.01), None),
            ("hi", "greedy"),
        )

    def test_completed_beam_wins_over_bad_first(self):
        g = first(chunk("repeated", capped=True))
        self.assertEqual(
            policy.select(self.proc, g, [chunk("good")]), ("good", "beam4")
        )

    def test_limit_without_eos(self):
        self.assertEqual(
            policy.select(self.proc, first(chunk("hi")), [chunk("bye", capped=True)]),
            ("hi", "greedy"),
        )

    def test_ctc_repeated_label_boundary(self):
        base = first(chunk("ok"))
        self.assertEqual(policy.minimum_frames(self.proc, "yes yes yes yes yes"), 9)
        self.assertEqual(
            policy.select(self.proc, base, [chunk("yes yes yes yes yes")]),
            ("ok", "greedy"),
        )
        text = "yes yes yes yes no"
        self.assertEqual(policy.minimum_frames(self.proc, text), 8)
        self.assertEqual(policy.select(self.proc, base, [chunk(text)]), (text, "beam4"))

    def test_joint_loop(self):
        g = first(chunk("hello world world world world", capped=True))
        b = chunk("hello world world world world world world")
        self.assertEqual(policy.select(self.proc, g, [b]), ("hello world", "recovered"))
        for alternative in [
            "other world world world world",
            "hello world world world",
            "hello WORLD WORLD WORLD WORLD",
        ]:
            with self.assertRaisesRegex(RuntimeError, "No reliable"):
                policy.select(self.proc, first(chunk(alternative, capped=True)), [b])
        natural = chunk("hello world world world world", frames=12)
        self.assertEqual(
            policy.select(self.proc, first(natural), [natural]),
            (natural["text"], "beam4"),
        )
        self.assertIsNone(policy.collapse_loop("ha ha ha ha ha"))
        self.assertIsNone(policy.collapse_loop(""))

    def test_neither_pass_safe(self):
        for g in (chunk(""), chunk("hi", capped=True), chunk("x x x")):
            with self.assertRaisesRegex(RuntimeError, "No reliable"):
                policy.select(self.proc, first(g), [chunk("x", capped=True)])

    def test_mixed_recording(self):
        g = first(chunk("first"), chunk("second"))
        self.assertEqual(
            policy.select(self.proc, g, [chunk("x", capped=True), chunk("last")]),
            ("first last", "mixed"),
        )
        with self.assertRaises(ValueError):
            policy.select(self.proc, g, [chunk("x")])
        with self.assertRaises(ValueError):
            policy.select(self.proc, g, [chunk("x", 3), chunk("last")])

    def test_alignment_receives_final_choice(self):
        runner = object.__new__(Skim)
        runner.model, runner.processor = object(), self.proc
        g = first(chunk("sane", 36))
        long = chunk(" ".join(["repeat"] * 446), 36, True)
        with (
            patch("milk_asr.model.read_audio", return_value="wav"),
            patch.object(runtime, "transcribe_batch", return_value=[g]),
            patch.object(policy, "decode", return_value=[[long]]),
            patch("milk_asr.model.align", return_value={"chunks": [1]}) as align,
        ):
            result = runner.transcribe("fixture")
            self.assertEqual(
                (result.text, result.words, result.decoding), ("sane", [1], "greedy")
            )
            self.assertEqual(align.call_args.args[3], "sane")
            self.assertEqual(runner.transcribe("fixture", timestamps=False).words, [])
            align.assert_called_once()


if __name__ == "__main__":
    unittest.main()
