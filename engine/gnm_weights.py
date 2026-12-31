"""Read the distributed GNM Head 4.0 archive locally without modifying the checkout."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
DIGEST = "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"


@lru_cache(maxsize=1)
def _archive():
    # The original standalone package also works with a single NPZ file.
    archive = MODEL_DIR / "gnm_head.npz"
    files = [archive] if archive.is_file() else [
        MODEL_DIR / f"gnm_head.npz.part{i:02d}" for i in (1, 2)
    ]
    for part in files:
        if not part.is_file():
            raise FileNotFoundError(f"Missing GNM Head 4.0 file: {part}. See README.md.")
    data = b"".join(part.read_bytes() for part in files)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("GNM Head 4.0 checksum mismatch. Check models/ against SHA256SUMS.")
    return data


def open_head():
    """Give each reader an independent cursor over the same verified model bytes."""
    return np.load(BytesIO(_archive()), allow_pickle=False)
