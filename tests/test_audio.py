"""Small offline tests. Run with python -m unittest discover -s tests."""

import unittest
from importlib.resources import files
from io import BytesIO

import numpy as np
import soundfile as sf

from milk_asr.model import read_audio


class AudioTests(unittest.TestCase):
    def test_demo(self):
        path = files("milk_asr").joinpath("example.flac")
        a = read_audio(path)
        self.assertTrue(3 < len(a) / 16000 < 5)
        for x in [path.read_bytes(), a, {"raw": a, "sampling_rate": 16000}]:
            np.testing.assert_array_equal(read_audio(x), a)

    def test_resample(self):
        a = np.zeros(8000, dtype="float32")
        buf = BytesIO()
        sf.write(buf, np.stack([a, a], axis=1), 8000, format="WAV")
        y = read_audio(buf.getvalue())
        self.assertEqual(y.shape, (16000,))
        np.testing.assert_array_equal(
            y, read_audio({"array": a, "sampling_rate": 8000})
        )

    def test_invalid(self):
        for x in [
            np.array([]),
            np.array([np.nan]),
            np.ones((1, 2)),
            b"bad audio",
            {"array": [0.1], "sampling_rate": 0},
            np.array([1, 2]),
        ]:
            with self.assertRaises(ValueError):
                read_audio(x)
