"""Copy two reviewed release scripts to the adapter directory and redirect input tensors."""

from pathlib import Path
import hashlib, sys

root = Path(sys.argv[1])
for name in ("recognize.py", "mbr_decode.py"):
    raw = (root / name).read_bytes()
    expected = {
        "recognize.py": "b16e0b19a65e1dde38b2df4b9a8320e810d8a885ceca15c125e2209b64e19935",
        "mbr_decode.py": "dbfc8cee47a2bb6a7d81a7b908d6c2bf97d80eb228653c02da644cd51ddcba49",
    }
    if hashlib.sha256(raw).hexdigest() != expected[name]:
        raise ValueError("Wrong source revision: " + name)
    code = raw.decode()
    if name == "mbr_decode.py":
        code = (
            code.replace(
                "prompt = req.decoder_input_ids.cuda()",
                "device = next(model.parameters()).device\n    prompt = req.decoder_input_ids.to(device)",
            )
            .replace("req.attention_mask.cuda()", "req.attention_mask.to(device)")
            .replace('to("cuda", torch.bfloat16)', "to(device, torch.float16)")
        )
    (Path(__file__).parent / name).write_text(code)
# Generate an independent BF16 CPU reference with the original voting policy.
source = (root / "mbr_decode.py").read_text()
source = source.replace(".cuda()", ".cpu()").replace(
    'to("cuda", torch.bfloat16)', 'to("cpu", torch.bfloat16)'
)
source = source.replace(
    "enc = model.get_encoder()(",
    "enc = model.get_encoder()(\n        output_hidden_states=[9,25],",
)
source = source.replace('"capped": caps}', '"capped": caps}, (req, enc)')
(Path(__file__).parent / "mbr_cpu.py").write_text(source)
