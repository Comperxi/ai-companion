"""Install the pinned CPU models. No network access during recognition."""
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/stt"
SENSE = BASE / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
REAZON = BASE / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
PARTS = [f"{key}-epoch-99-avg-1.int8.onnx" for key in ("encoder", "decoder", "joiner")]


def install(folder, digest, files):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder.with_suffix(".tar.bz2")
    if not archive.exists():
        temp = archive.with_suffix(".part")
        url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + archive.name
        urllib.request.urlretrieve(url, temp)
        with temp.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {temp}")
        temp.replace(archive)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {archive}")
    pending = set(files + ["tokens.txt"])
    with tarfile.open(archive, "r|bz2") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in pending:
                with tar.extractfile(member) as src, (folder / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                pending.remove(name)
    if pending:
        raise ValueError(pending)


if __name__ == "__main__":
    install(SENSE, "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e", ["model.int8.onnx"])
    install(REAZON, "e0981d0d5d7b446d41010831b59091ebf57d2aa7b79980f67ca37af460b5842d", PARTS)
