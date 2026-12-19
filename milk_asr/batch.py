"""Bounded, offline English verbatim transcription."""

from threading import Lock, active_count
import sys
import torch
from .model import Skim, read_audio
from .assets import MODEL_ID


class SkimBatch:
    """Use as a context manager. Pass up to 256 short recordings per call.

    reduced_precision: CPU only, off by default. Where the CPU has AMX, the matrix
    products of the encoder and the alignment heads, and the decoder's over the encoder
    frames and over prompts of more than 32 rows, keep a 16-bit significand of each
    activation instead of FP32's 24 bits. This is faster, but results no longer track
    FP32 arithmetic, and a near tie between two words can resolve differently.
    """

    def __init__(
        self,
        device="cpu",
        *,
        model_id=MODEL_ID,
        cache_dir=None,
        local_files_only=False,
        reduced_precision=False,
    ):
        if device not in ("cpu", "t4"):
            raise ValueError("Use cpu or t4")
        if reduced_precision and device != "cpu":
            raise ValueError("reduced_precision applies to the CPU queue only")
        self.device = device
        self._lock = Lock()
        self._closed = False
        self._pool = None
        self._graphs = {}
        if device == "cpu":
            if (
                sys.platform != "linux"
                or torch.cuda.is_initialized()
                or active_count() != 1
            ):
                raise RuntimeError(
                    "Use a fresh single-threaded Linux CPU process before CUDA initialization"
                )
            torch.set_num_threads(1)
        elif not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            7,
            5,
        ):
            raise RuntimeError("Use a Tesla T4 and CUDA-enabled PyTorch")
        engine = Skim(
            device="cpu",
            model_id=model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self._processor = engine.processor
        if device == "cpu":
            from ._cpu import fold, QueueCPU

            self._model = fold(engine.model)
            if reduced_precision:
                from ._amx import reduce_precision

                reduce_precision(self._model)
            self._pool = QueueCPU(self._model, self._processor)
        else:
            self._gpu = torch.cuda.current_device()
            with torch.inference_mode():
                model = engine.model.half()
                model.alignment_head.float()
                for v in list(model.parameters()) + list(model.buffers()):
                    if v.is_floating_point() and not torch.isfinite(v).all():
                        raise ValueError("Nonfinite FP16 weights")
                self._model = model.cuda().eval()

    def transcribe(self, recordings, *, timestamps=True):
        """Return (text, decoding route, word chunks) tuples in input order."""
        with self._lock:
            if self._closed:
                raise RuntimeError("SkimBatch is closed")
            if (
                not isinstance(recordings, (list, tuple))
                or not 1 <= len(recordings) <= 256
            ):
                raise ValueError("Provide a list of 1 to 256 recordings")
            xs = [read_audio(x) for x in recordings]
            if any(not 1600 <= len(x) <= 176000 for x in xs):
                raise ValueError("Each recording must be 0.1 to 11 seconds")
            if self._pool is not None:
                return self._pool.run(xs, timestamps=timestamps)
            from ._t4 import pipeline

            with torch.cuda.device(self._gpu):
                return pipeline(
                    self._model,
                    self._processor,
                    xs,
                    self._graphs,
                    timestamps=timestamps,
                )

    def __enter__(self):
        if self._closed:
            raise RuntimeError("SkimBatch is closed")
        return self

    def close(self):
        self.__exit__(None, None, None)

    def __exit__(self, *exc):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._pool is not None:
                self._pool.__exit__(*exc)
                self._pool = None
            self._graphs.clear()
            self._model = self._processor = None
