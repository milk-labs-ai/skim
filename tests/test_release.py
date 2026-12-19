"""Offline release checks with no model or network dependency."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from milk_asr import assets, policy


class ReleaseTests(unittest.TestCase):
    def test_policy_boundary(self):
        for text, logp, retry in [
            ("hello", -0.07999, False),
            ("hello", -0.08, True),
            ("hello", -0.25, True),
            (" ", 0, True),
        ]:
            with self.subTest(text=text, logp=logp):
                self.assertEqual(policy.route(text, logp), retry)
        self.assertEqual(policy.BEAMS, 4)

    def test_finalize(self):
        self.assertEqual(policy.finalize("Well... I think\u2026 so"), "Well I think so")
        self.assertEqual(policy.finalize("no " * 9 + "way"), ("no " * 9 + "way").strip())
        self.assertEqual(policy.finalize("So " + "TH, " * 12 + "right"), "So TH, right")
        self.assertEqual(policy.finalize("a b " * 10 + "c"), "a b c")
        self.assertEqual(policy.finalize("plain text"), "plain text")

    def test_packed_metadata(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "config.json").read_text())
        quant = cfg["quantization_config"]
        self.assertEqual(quant["bits"], 4)
        self.assertEqual(quant["packed_dtype"], "uint8")
        self.assertEqual(quant["group_size"], 128)

    def test_only_selected_files_requested(self):
        with tempfile.TemporaryDirectory() as temp:
            for format, target in [
                ("safetensors", assets.SAFE),
                ("compact", assets.COMPACT),
            ]:
                with (
                    self.subTest(format=format),
                    patch.object(
                        assets, "snapshot_download", return_value=temp
                    ) as download,
                ):
                    with self.assertRaises(FileNotFoundError):
                        assets.resolve(assets.MODEL_ID, format, temp, True)
                    kwargs = download.call_args.kwargs
                    self.assertEqual(kwargs["revision"], assets.REVISION)
                    self.assertEqual(len(kwargs["revision"]), 40)
                    self.assertIs(kwargs["token"], False)
                    self.assertTrue(kwargs["local_files_only"])
                    paths = set(kwargs["allow_patterns"])
                    self.assertEqual(
                        paths,
                        {p for p in assets.HASHES if p.startswith("02_r2a_w4/")}
                        | {target},
                    )

    def test_corrupt_file_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in assets.HASHES:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Wrong file hash"):
                assets.resolve(root, "safetensors", None, True)

    def test_unsupported_format(self):
        with self.assertRaisesRegex(ValueError, "safetensors or compact"):
            assets.resolve(assets.MODEL_ID, "unknown", None, True)
