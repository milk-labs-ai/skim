import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from adapter import Capture, run


class Tests(unittest.TestCase):
    def test_timing_layers_are_configured_per_model(self):
        for layer in [18, 24]:
            model = Mock()
            model.config.alignment_head_config = SimpleNamespace(
                word_timestamp_layer=8, word_boundary_layer=layer
            )
            a, b = Capture(model), Capture(model)
            enc = a.get_encoder()("features", "mask")
            model.get_encoder.return_value.assert_called_once_with(
                input_features="features",
                attention_mask="mask",
                output_hidden_states=[9, layer + 1],
            )
            self.assertEqual(a.inputs, (enc, "features", "mask"))
            self.assertIsNone(b.inputs)

    def test_reject_invalid_audio(self):
        for batch in ([], [np.zeros(1599)], [np.zeros(560001)], [np.zeros((16000, 2))]):
            with self.assertRaises(ValueError):
                run("skim", None, None, batch)


if __name__ == "__main__":
    unittest.main()
