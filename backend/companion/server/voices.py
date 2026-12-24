"""The reference voices the TTS can clone: the repository's, the user's own, and newly designed candidates."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from ..config import ROOT

ASSETS = ROOT / "assets" / "voice"
_NAME = re.compile(r"^[\w\-぀-ヿ一-鿿 ]{1,40}$")


@dataclass
class Voice:
    id: str
    name: str
    group: str                 # "default" | "saved" | "user" | "candidate"
    wav: Path
    text: str

    def public(self) -> dict:
        data = asdict(self)
        data.pop("wav")
        return data


class VoiceLibrary:
    def __init__(self, data_dir: Path, assets: Path = ASSETS) -> None:
        self.folder = data_dir / "voices"
        self.assets = assets

    def _voice(self, vid: str, name: str, group: str, wav: Path) -> Voice | None:
        txt = wav.with_suffix(".txt")
        if not (wav.is_file() and txt.is_file()):
            return None
        return Voice(vid, name, group, wav, txt.read_text(encoding="utf-8").strip())

    def list(self) -> list[Voice]:
        found = [self._voice("default", "既定の声", "default", self.assets / "voice_ref.wav")]
        found += [self._voice(f"saved:{w.stem}", w.stem, "saved", w)
                  for w in sorted((self.assets / "saved").glob("*.wav")) if not w.stem.endswith("_raw")]
        found += [self._voice(f"user:{w.stem}", w.stem, "user", w) for w in sorted(self.folder.glob("*.wav"))]
        found += [self._voice(f"cand:{w.parent.name}:{w.stem}", f"{w.parent.name} {w.stem}", "candidate", w)
                  for w in sorted(self.folder.glob("candidates/*/*.wav"), reverse=True)]
        return [v for v in found if v]

    def get(self, vid: str) -> Voice:
        for v in self.list():                  # only listed ids exist: no paths are built from user input
            if v.id == vid:
                return v
        raise KeyError(f"voice not found: {vid}")

    def save(self, vid: str, name: str) -> Voice:
        """Keep a candidate (or copy any voice) under a name of the user's choosing."""
        name = name.strip()
        if not _NAME.match(name):
            raise ValueError("名前は40文字以内の文字・数字・空白・- _ にしてください")
        source = self.get(vid)
        target = self.folder / f"{name}.wav"
        if target.exists():
            raise ValueError("同じ名前の声があります")
        self.folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(source.wav, target)
        target.with_suffix(".txt").write_text(source.text, encoding="utf-8")
        return self.get(f"user:{name}")

    def delete(self, vid: str) -> None:
        voice = self.get(vid)
        if voice.group not in ("user", "candidate"):
            raise ValueError("この声は削除できません")
        voice.wav.unlink()
        voice.wav.with_suffix(".txt").unlink(missing_ok=True)
        folder = voice.wav.parent
        if voice.group == "candidate" and not any(folder.glob("*.wav")):
            shutil.rmtree(folder, ignore_errors=True)

    def new_candidate_folder(self) -> Path:
        folder = self.folder / "candidates" / datetime.now().strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        return folder


def design(folder: Path, instruct: str, text: str, language: str, count: int, timeout_s: float = 900) -> None:
    """Run VoiceDesign in the TTS environment (it needs the GPU memory the TTS worker uses)."""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found on PATH")
    (folder / "instruct.txt").write_text(instruct, encoding="utf-8")
    (folder / "text.txt").write_text(text, encoding="utf-8")
    log = ROOT / "results" / "logs" / "voice_design.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [uv, "run", "--project", "workers/tts", "python", "workers/tts/design.py", "--folder", str(folder),
           "--language", language, "--n", str(count)]
    with open(log, "w", encoding="utf-8", errors="replace") as out:
        done = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, timeout=timeout_s)
    if done.returncode:
        raise RuntimeError(f"声の作成に失敗しました（{log} を確認してください）")
