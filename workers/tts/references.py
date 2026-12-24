"""Which reference voice reads which language.

A language can have its own reference, made from the selected voice (bench/make_voice_en.py for English,
bench/make_voice_lang.py for any language): read with a reference in another language, the accent carries over
(e.g. a Chinese voice reading Japanese). The files are named after the content of the voice they were made from,
so choosing or replacing the voice never leaves another voice's reference in use.

  <language folder>/<key of the voice>.wav and .txt      (folders: en, ja, zh)
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def voice_key(wav: str | Path) -> str:
    return hashlib.sha256(Path(wav).read_bytes()).hexdigest()[:16]


def _text(value: str) -> str:
    """The transcript, given as the text itself or as the path of a .txt file."""
    return Path(value).read_text(encoding="utf-8").strip() if Path(value).is_file() else value


def load(ref_audio: str, ref_text: str, en_folder: str = "", ja_folder: str = "",
         zh_folder: str = "") -> dict[str, dict[str, str]]:
    """The references by language: "" is the voice itself; "English" / "Japanese" / "Chinese" the voice's own
    reference for that language, if there is one."""
    references = {"": {"ref_audio": ref_audio, "ref_text": _text(ref_text)}}
    folders = {"English": en_folder, "Japanese": ja_folder, "Chinese": zh_folder}
    key = voice_key(ref_audio) if any(folders.values()) else ""
    for language, folder in folders.items():
        if not folder:
            continue
        wav = Path(folder) / f"{key}.wav"
        transcript = wav.with_suffix(".txt")
        if wav.is_file() and transcript.is_file():
            references[language] = {"ref_audio": str(wav), "ref_text": transcript.read_text(encoding="utf-8").strip()}
    return references


def for_language(references: dict[str, dict[str, str]], language: str) -> dict[str, str]:
    return references.get(language) or references[""]
