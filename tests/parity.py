"""Opt-in CPU smoke test of the wheel against the tagged Hub pipeline."""

from importlib.resources import files

import torch
from transformers import pipeline

from milk_asr import MODEL_ID, Skim

torch.set_num_threads(2)
audio = files("milk_asr").joinpath("example.flac").read_bytes()
result = Skim.from_pretrained(device="cpu").transcribe(audio)
assert (
    result.text
    == "The train leaves at nine in the morning. Please meet me at the station."
)
assert len(result.words) == 14
recognizer = pipeline(
    "automatic-speech-recognition",
    model=MODEL_ID,
    revision="v0.5.2",
    trust_remote_code=True,
    device="cpu",
)
assert recognizer(audio, return_timestamps="word") == {
    "text": result.text,
    "chunks": result.words,
}
print("Demo transcript and all 14 word intervals matched.")
