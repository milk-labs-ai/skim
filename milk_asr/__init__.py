"""Local English ASR with Skim."""

from .assets import MODEL_ID, REVISION
from .model import Skim, Transcript
from .batch import SkimBatch

__version__ = "0.5.4"
__all__ = ["MODEL_ID", "REVISION", "Skim", "Transcript", "SkimBatch"]
