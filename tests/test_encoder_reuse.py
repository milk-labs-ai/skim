"""Exercise the real routing and alignment paths without downloading weights."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from milk_asr import Skim, Transcript, policy, runtime


class EncoderReuseTests(unittest.TestCase):
    def setUp(self):
        engine = self.engine = Skim.__new__(Skim)
        engine.device = "cpu"
        m = engine.model = Mock()
        m.parameters.side_effect = lambda: iter([torch.zeros(1)])
        cfg = m.config.alignment_head_config
        cfg.word_timestamp_layer = 8
        cfg.word_boundary_layer = 18
        self.encoder = m.get_encoder.return_value
        self.wav = np.zeros(16000, dtype="float32")
        self.features = torch.zeros(2, 3, 4)
        self.mask = torch.ones(2, 3)
        inputs = dict(input_features=self.features, attention_mask=self.mask,
                      decoder_input_ids=torch.ones(2, 6, dtype=torch.long))
        self.prepare = self.enterContext(patch.object(
            runtime, "_prepare_model_inputs", return_value=(inputs, torch.tensor([[0, 0], [0, 1]]))
        ))
        self.confidence = self.enterContext(patch.object(
            runtime, "compute_greedy_confidence", return_value=([-0.01, -0.01], [])
        ))
        p = engine.processor = Mock()
        p.batch_decode.return_value = ["one", "two"]
        self.words = [{"text": "one", "timestamp": (0.05, 0.32)}]
        p.align_word_timestamps.return_value = [{"chunks": self.words}]

    def test_one_pass_and_chunk_mapping(self):
        result = self.engine.transcribe(self.wav, mode="clean")
        self.assertEqual(result, Transcript("one two", self.words, -0.01, "greedy"))
        self.prepare.assert_called_once()
        self.assertEqual(self.prepare.call_args.kwargs["transcript_mode"], "clean")
        self.encoder.assert_called_once_with(
            input_features=self.features, attention_mask=self.mask, output_hidden_states=[9, 19]
        )
        m = self.engine.model
        enc = self.encoder.return_value
        self.assertIs(m.generate.call_args.kwargs["encoder_outputs"], enc)
        m.get_alignment_logits.assert_called_once_with(enc, self.features, self.mask)
        self.engine.processor.align_word_timestamps.assert_called_once_with(
            ["one two"], m.get_alignment_logits.return_value, self.mask,
            language="en", audio_chunk_index=[[0, 0], [0, 1]]
        )

    def test_retry_aligns_final_text(self):
        self.confidence.return_value = ([-0.2, -0.2], [])
        with patch.object(policy, "decode", return_value=["corrected"]):
            result = self.engine.transcribe(self.wav)
        self.assertEqual(result.decoding, "beam4")
        self.encoder.assert_called_once()
        self.assertEqual(self.engine.processor.align_word_timestamps.call_args.args[0], ["corrected"])

    def test_no_timestamps_skips_hidden_layers(self):
        self.assertEqual(self.engine.transcribe(self.wav, timestamps=False).words, [])
        self.assertNotIn("output_hidden_states", self.encoder.call_args.kwargs)
        self.engine.model.get_alignment_logits.assert_not_called()

    def test_empty_retry_skips_alignment(self):
        self.engine.processor.batch_decode.return_value = ["", ""]
        with patch.object(policy, "decode", return_value=[""]):
            self.assertEqual(self.engine.transcribe(self.wav).words, [])
        self.engine.model.get_alignment_logits.assert_not_called()
