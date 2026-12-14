"""Fetch only data, never Python code. Hashes are pinned in the installed package."""

from pathlib import Path

from huggingface_hub import constants, snapshot_download

from .codec import BASE_SHA, digest, unpack

MODEL_ID = "milk-labs/skim-0.5_cohere-transcribe-2.0-nano"
REVISION = "6f242d9195f7e14e3279a11253cd0f0768a38a0b"
SAFE = "model.safetensors"
COMPACT = "weights/model.r2z"
HASHES = {
    "02_r2a_w4/alignment_tokenizer/tokenizer.json": "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
    "02_r2a_w4/alignment_tokenizer/tokenizer_config.json": "dbba943f9e659f56aef25440a9076c7a1a33966196965105fb3216bef125dc29",
    "02_r2a_w4/chat_template.jinja": "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
    "02_r2a_w4/config.json": "6c6561e3ecf19735a24ba4fb089f22e87f9b64b772c232d2f6eb900edcfa0ae8",
    "02_r2a_w4/processor_config.json": "21c6aae7fec5de8e036425055ff92a6978b781eff62328307e3d7bcbb42005b5",
    "02_r2a_w4/quant_config.json": "ba0d34a2490fe234ff63afd8e0281ddc307a5584ce02b117e3c353bb1435af25",
    "02_r2a_w4/tokenizer.json": "abd5081aa6bc2ac09d2ed1bbff6d5b8ac8d1e85bfe6aab3fb36906beb67619a2",
    "02_r2a_w4/tokenizer_config.json": "7d7c4fd6a3f4759a78e9e97c7b756157a3754d4b7e06431d7c0f0ff63f1b0397",
    "weights/model.r2z": "b9c484618d86f9bd9dcd17a8147de97cae46da82f062962ee3ab111e634a119b",
    "model.safetensors": "29791be09bb4ca003608f1f2d79a9761a066022d8f0ff527a6d6c64308d8b77b",
}


def resolve(source, format, cache_dir, local_files_only):
    if format not in ("compact", "safetensors"):
        raise ValueError("Choose safetensors or compact")
    target = SAFE if format == "safetensors" else COMPACT
    paths = [k for k in HASHES if k.startswith("02_r2a_w4/")] + [target]
    if str(source) == MODEL_ID:
        root = Path(
            snapshot_download(
                MODEL_ID,
                revision=REVISION,
                cache_dir=cache_dir,
                allow_patterns=paths,
                local_files_only=local_files_only,
                token=False,
            )
        )
    else:
        root = Path(source).expanduser()
        if not root.is_dir():
            raise ValueError(f"Expected {MODEL_ID} or a local Skim directory")
    for key in paths:
        path = root / key
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Download the selected format before offline use."
            )
        if digest(path) != HASHES[key]:
            raise ValueError(
                f"Wrong file hash for {path}. Restore the pinned release before retrying."
            )
    weights = root / target
    if target == COMPACT:
        dest = (
            Path(cache_dir or constants.HF_HUB_CACHE).expanduser()
            / "milk-asr"
            / (BASE_SHA + ".pt")
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        unpack(weights, dest)
        weights = dest
    return root / "02_r2a_w4", weights
