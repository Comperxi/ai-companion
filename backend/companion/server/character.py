"""Editing the character from the GUI. The repository's files stay as they are: the first save copies the
character into the data folder, and that copy is used from then on (delete it to go back)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import yaml

from ..config import ROOT
from ..persona import load_persona
from ..persona.loader import CHAR_DIR, character_profile, is_character

MODELS = ROOT / "assets" / "models"                      # 3D models (not in git)

PORTRAIT_STATES = ("idle", "listening", "thinking", "speaking", "speaking_open")
_PNG = b"\x89PNG\r\n\x1a\n"
MAX_PORTRAIT = 8 * 1024 * 1024


class CharacterStore:
    def __init__(self, data_dir: Path, char_id: str = "default", base: Path = CHAR_DIR) -> None:
        self.id = char_id
        self.builtin = base
        self.custom_base = data_dir / "characters"
        # pictures belong to a character; the first character's stay where they have always been
        self.portraits = data_dir / "portraits" if char_id == "default" else data_dir / "portraits" / char_id

    @property
    def base(self) -> Path:
        """The folder that holds the character in use."""
        return self.custom_base if (self.custom_base / self.id).is_dir() else self.builtin

    def load(self):
        return load_persona(self.id, self.base)

    def read(self) -> dict:
        folder = self.base / self.id
        persona = self.load()
        examples = {f.stem: f.read_text(encoding="utf-8") for f in sorted((folder / "fewshot").glob("*.yaml"))}
        profile = persona.profile.get("profile") or {}
        credits = persona.profile.get("credits") or {}
        return {"id": self.id, "credits": [str(v) for v in credits.values()],
                "custom": self.base == self.custom_base, "name": profile.get("name") or "",
                "user_address": profile.get("user_address") or "", "system": persona.system,
                "examples": examples, "portraits": self.portrait_states(),
                "model": self.model_path() is not None}

    def save(self, name: str, user_address: str, system: str, examples: dict[str, str]) -> None:
        """Write the edited character, only if it still loads."""
        if not system.strip():
            raise ValueError("性格と口調の指示が空です")
        for label, value in (("名前", name), ("呼び方", user_address)):
            if len(value) > 40 or "\n" in value:
                raise ValueError(f"{label}は40文字以内の1行にしてください")
        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / self.id
            shutil.copytree(self.base / self.id, draft)
            (draft / "system.md").write_text(system.strip() + "\n", encoding="utf-8")
            profile = yaml.safe_load((draft / "profile.yaml").read_text(encoding="utf-8")) or {}
            profile.setdefault("profile", {})
            profile["profile"]["name"] = name.strip() or None
            profile["profile"]["user_address"] = user_address.strip() or None
            (draft / "profile.yaml").write_text(
                yaml.safe_dump(profile, allow_unicode=True, sort_keys=False), encoding="utf-8")
            for lang, text in examples.items():
                if lang not in ("ja", "en", "zh"):
                    raise ValueError(f"unknown language {lang}")
                (draft / "fewshot" / f"{lang}.yaml").write_text(text, encoding="utf-8")
            try:
                load_persona(self.id, Path(tmp))
            except Exception as e:
                raise ValueError(f"会話例を読み込めません: {type(e).__name__}: {e}") from None
            target = self.custom_base / self.id
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(draft, target)

    def reset(self) -> None:
        shutil.rmtree(self.custom_base / self.id, ignore_errors=True)

    def model_path(self, models: Path = MODELS) -> Path | None:
        """The character's 3D model, if its bundled profile names one inside assets/models and it is there.
        The user's edited copy of a character is not asked: it cannot point the screen at another file."""
        if not is_character(self.id, self.builtin):
            return None
        named = character_profile(self.id, self.builtin).get("model")
        if not named:
            return None
        path = (ROOT / str(named)).resolve()
        if path.suffix.lower() != ".vrm" or not path.is_relative_to(models.resolve()) or not path.is_file():
            return None
        return path

    # ---- portraits ---------------------------------------------------------------------------------
    def portrait_states(self) -> list[str]:
        return [s for s in PORTRAIT_STATES if (self.portraits / f"{s}.png").is_file()]

    def portrait_path(self, state: str) -> Path:
        if state not in PORTRAIT_STATES:
            raise KeyError(f"unknown portrait {state}")
        return self.portraits / f"{state}.png"

    def save_portrait(self, state: str, data: bytes) -> None:
        path = self.portrait_path(state)
        if not data.startswith(_PNG) or len(data) > MAX_PORTRAIT:
            raise ValueError("8MB以下のPNG画像にしてください")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete_portrait(self, state: str) -> None:
        self.portrait_path(state).unlink(missing_ok=True)
