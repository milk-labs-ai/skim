import unittest
from unittest.mock import patch
import numpy as np
from milk_asr import SkimBatch, __version__


class BatchTest(unittest.TestCase):
    def test_api(self):
        self.assertEqual(__version__, "0.5.4")
        with self.assertRaises(ValueError):
            SkimBatch("cuda")
        with self.assertRaisesRegex(ValueError, "CPU"):
            SkimBatch("t4", reduced_precision=True)

    @patch("torch.cuda.is_available", return_value=False)
    def test_missing_gpu(self, _):
        with self.assertRaisesRegex(RuntimeError, "T4"):
            SkimBatch("t4")

    @patch("milk_asr.batch.sys.platform", "linux")
    @patch("milk_asr.batch.active_count", return_value=1)
    @patch("torch.cuda.is_initialized", return_value=False)
    @patch("torch.set_num_threads")
    @patch("milk_asr.batch.Skim")
    @patch("milk_asr._cpu.fold")
    @patch("milk_asr._cpu.QueueCPU")
    def test_queue(self, pool, *_):
        audio = np.zeros(1600, dtype=np.float32)
        with SkimBatch() as model:
            for invalid in (
                [],
                [audio] * 257,
                [audio[:100]],
                [np.full_like(audio, np.nan)],
            ):
                with self.assertRaises(ValueError):
                    model.transcribe(invalid)
            model.transcribe([audio])
            self.assertTrue(pool.return_value.run.call_args.kwargs["timestamps"])
            model.transcribe([audio], timestamps=False)
            self.assertFalse(pool.return_value.run.call_args.kwargs["timestamps"])
        model.close()
        pool.return_value.__exit__.assert_called_once()
        with self.assertRaises(RuntimeError):
            model.transcribe([audio])

    @patch("milk_asr.batch.sys.platform", "linux")
    @patch("milk_asr.batch.active_count", return_value=1)
    @patch("torch.cuda.is_initialized", return_value=False)
    @patch("torch.set_num_threads")
    @patch("milk_asr.batch.Skim")
    @patch("milk_asr._amx.reduce_precision")
    @patch("milk_asr._cpu.fold")
    @patch("milk_asr._cpu.QueueCPU")
    def test_reduced_precision(self, pool, fold, reduce, *_):
        with SkimBatch():
            reduce.assert_not_called()
        with SkimBatch(reduced_precision=True):
            reduce.assert_called_once_with(fold.return_value)
