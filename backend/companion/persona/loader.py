"""Load a character definition from config/characters/<id>/."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CHAR_DIR = ROOT / "config" / "characters"


@dataclass(frozen=True)
class Example:
    lang: str
    cat: str
    user: str
    reply: str
    core: bool = False


@dataclass
class Persona:
    id: str
    system: str                       # system.md (static core prompt)
    profile: dict                     # profile.yaml (full structured data)
    examples: list[Example] = field(default_factory=list)

    @property
    def core_examples(self) -> list[Example]:
        return [e for e in self.examples if e.core]

    def examples_for(self, lang: str) -> list[Example]:
        return [e for e in self.examples if e.lang == lang]

    @property
    def stage_directive(self) -> str:
        rel = self.profile.get("relationship") or {}
        stages = rel.get("stages") or []
        i = int(rel.get("stage", 0))
        return (stages[i].get("directive") or "").strip() if 0 <= i < len(stages) else ""

    @property
    def generation(self) -> dict:
        return self.profile.get("generation") or {}


_CHAR_ID = re.compile(r"[a-z0-9_-]{1,40}")


def is_character(char_id: str, base: Path | None = None) -> bool:
    """A plain id (never a path) that has a character folder."""
    return bool(_CHAR_ID.fullmatch(char_id)) and ((base or CHAR_DIR) / char_id / "profile.yaml").is_file()


def character_profile(char_id: str, base: Path | None = None) -> dict:
    return yaml.safe_load(((base or CHAR_DIR) / char_id / "profile.yaml").read_text(encoding="utf-8")) or {}


def character_voice(char_id: str) -> str:
    """The id (in the voice library) of the voice the character speaks with unless another one was chosen."""
    return (character_profile(char_id).get("voice") if is_character(char_id) else None) or "default"


def list_characters(base: Path | None = None) -> list[dict]:
    """The characters that can be chosen: [{id, name}]."""
    base = base or CHAR_DIR
    found = []
    for d in sorted(base.iterdir()):
        if is_character(d.name, base):
            name = (character_profile(d.name, base).get("profile") or {}).get("name")
            found.append({"id": d.name, "name": name or ""})
    return found


def load_persona(char_id: str = "default", base: Path | None = None) -> Persona:
    d = (base or CHAR_DIR) / char_id
    if not d.is_dir():
        raise FileNotFoundError(f"character not found: {d}")
    system = (d / "system.md").read_text(encoding="utf-8").strip()
    profile = yaml.safe_load((d / "profile.yaml").read_text(encoding="utf-8")) or {}
    examples: list[Example] = []
    for f in sorted((d / "fewshot").glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        lang = data.get("lang") or f.stem
        for e in data.get("examples") or []:
            examples.append(Example(lang=lang, cat=e.get("cat", ""), user=str(e["user"]),
                                    reply=str(e["reply"]), core=bool(e.get("core", False))))
    return Persona(id=char_id, system=system, profile=profile, examples=examples)
