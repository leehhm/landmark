"""Reassemble the bundled photo checkpoints on demand, without network access."""
import hashlib
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
POINTS = ROOT / "landmark_468/best.pt"
PARSER = ROOT / "FaceSegmentation/checkpoints/best.pt"
CHECKPOINTS = {
    POINTS: (2, "566baa0e2d987d586761e782d99a3d31c82e2b2b6081c7f0d371239e966117a8"),
    PARSER: (8, "cd6098489158fe84035cec6b62fb367c4b20a26ac48134118e134488c96bebc3"),
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}. No file overwritten. Check SHA256SUMS.")


def prepare(path):
    """Restore only our bundled models. Leave user-supplied checkpoint paths alone."""
    path = Path(path).expanduser().absolute()
    if path not in CHECKPOINTS:
        return path
    count, expected = CHECKPOINTS[path]
    if path.exists():
        verify(path, expected)
        return path
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".weights-") as tmp:
        temp = Path(tmp) / path.name
        with temp.open("xb") as output:
            for i in range(1, count + 1):
                part = path.with_name(f"{path.name}.part{i:02d}")
                with part.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
        verify(temp, expected)
        try:
            os.link(temp, path)  # Atomic publication, including concurrent first use.
        except FileExistsError:
            verify(path, expected)
    return path


if __name__ == "__main__":
    for checkpoint in CHECKPOINTS:
        print("Verified", prepare(checkpoint).relative_to(ROOT))
