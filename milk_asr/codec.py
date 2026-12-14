"""Reversible container for the vendor's torch ZIP. No unpickling during reconstruction."""

import hashlib
import struct
import tempfile
from pathlib import Path

import numpy as np
import zstandard as zstd

BASE_SHA = "e5ba143436c383e74c59c1af4a2a669aa8d52f0e46c7b55a2abcf424793a9821"


def joinplanes(data):
    p = np.frombuffer(data, dtype="uint8").reshape(2, -1).astype("<u2")
    return ((p[0] & 128) << 8) | (p[1] << 7) | (p[0] & 127)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(src, dest):
    dest = Path(dest)
    if dest.exists():
        if digest(dest) != BASE_SHA:
            raise ValueError("Existing file does not match R2a")
        return
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, suffix=".partial", delete=False
    ) as handle:
        tmp = Path(handle.name)
    try:
        with open(src, "rb") as f, open(tmp, "wb") as o:
            dec = zstd.ZstdDecompressor()
            while header := f.read(9):
                typ, n = struct.unpack("<BQ", header)
                if n > 300000000 or typ not in (0, 1):
                    raise ValueError("Invalid record")
                b = dec.decompress(f.read(n))
                if typ:
                    b = (joinplanes(b).astype("<u4") << 16).tobytes()
                o.write(b)
                if o.tell() > 289458705:
                    raise ValueError("Length mismatch")
        if digest(tmp) != BASE_SHA:
            raise ValueError("Restored backbone checksum mismatch")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
