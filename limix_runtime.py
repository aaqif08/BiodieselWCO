"""Install and locate the official LimiX source matched to the released 2M weights."""
import hashlib
import io
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "98f5b556713cdea318e40cd37f50f002755f9283"
ARCHIVE_SHA256 = "b62074417dfcd1617a374f82196ec4c905250729dfee1154ce5f7c6c80363568"
CHECKPOINT_SHA256 = "16f385d5201dc17cd6a8eb18becb0b4f8b3603838423b9f06062106acc965513"
SOURCE = Path(__file__).resolve().parent / "checkpoints" / f"LimiX-{REVISION}"


def install():
    if (SOURCE / "inference/predictor.py").is_file():
        return
    url = f"https://codeload.github.com/limix-ldm-ai/LimiX/zip/{REVISION}"
    with urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Official LimiX source archive checksum mismatch")
    SOURCE.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SOURCE.parent) as staging, ZipFile(io.BytesIO(content)) as archive:
        checkout = Path(staging) / SOURCE.name
        for entry in archive.namelist():
            relative = Path(entry).relative_to(SOURCE.name)
            if relative == Path("LICENSE.txt") or (
                relative.parts and relative.parts[0] in {"config", "inference", "model", "utils"}
                and relative.suffix in {".py", ".json"}
            ):
                target = checkout / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
        checkout.rename(SOURCE)


def predictor_for_2m():
    if not (SOURCE / "inference/predictor.py").is_file():
        raise ModuleNotFoundError("Run python limix_runtime.py to install the official LimiX-2M CPU runtime")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from inference.predictor import LimiXPredictor

    return LimiXPredictor


if __name__ == "__main__":
    install()
    print(SOURCE)
