"""Reproduce and verify Skim's SafeTensors export from the public compact weights."""

import argparse
from pathlib import Path
import tempfile
from safetensors.torch import load_file, save_file
import torch
from milk_asr.assets import HASHES, COMPACT
from milk_asr.codec import BASE_SHA, unpack, digest


def convert(src, output):
    if digest(src) != HASHES[COMPACT]:
        raise ValueError("Unexpected compact checkpoint")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        packed = Path(d) / "restored.pt"
        unpack(src, packed)
        sd = torch.load(packed, map_location="cpu", weights_only=True)
        dest = Path(d) / "model.safetensors"
        save_file(
            {k: v.contiguous() for k, v in sd.items()},
            dest,
            metadata={
                "format": "pt",
                "source_sha256": BASE_SHA,
                "quantization": "R2a_Had128_GPTQ_W4_Emb4",
            },
        )
        new = load_file(dest)
        if sd.keys() != new.keys():
            raise ValueError("Tensor keys changed")
        for k, v in sd.items():
            w = new[k]
            if (
                w.dtype != v.dtype
                or w.shape != v.shape
                or not torch.equal(
                    v.contiguous().reshape(-1).view(torch.uint8),
                    w.reshape(-1).view(torch.uint8),
                )
            ):
                raise ValueError(k)
        del new, w
        dest.rename(output)
        print("Verified", len(sd), "tensors. File SHA-256", digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
