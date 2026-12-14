"""Local English ASR with Skim."""

from .assets import MODEL_ID, REVISION
from .model import Skim, Transcript

__version__ = "0.5.2"
__all__ = ["MODEL_ID", "REVISION", "Skim", "Transcript"]
