"""Settings changed from the GUI. They are kept in <data dir>/settings.json and laid over config/app.yaml,
which is never rewritten.

Each setting says how much has to be restarted for it to take effect:
  live     nothing         loop     the listening loop and playback
  asr      the ASR worker  voice    the TTS worker
  session  the conversation (model, history limits)
  discord  the Discord bot
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from ..config import AppConfig
from ..persona.loader import character_voice, is_character

# Each character remembers its own choice of these. The "default" character keeps the plain key (as stored before
# there was more than one character); the others are stored as "<key>@<character>".
PER_CHARACTER = ("voice",)

EFFECTS = ("live", "loop", "asr", "voice", "session", "discord")


@dataclass(frozen=True)
class Setting:
    kind: type
    effect: str
    default: Callable[[AppConfig], Any]
    low: float | None = None
    high: float | None = None
    choices: tuple | None = None
    optional: bool = False                    # None is a valid value
    attr: str | None = None                   # where it lives in AppConfig, e.g. "voice.vad_silence_ms"
    valid: Callable[[Any], bool] | None = None


def _at(attr: str, kind: type, effect: str, **kw) -> Setting:
    section, name = attr.split(".") if "." in attr else (None, attr)

    def default(config: AppConfig):
        return getattr(getattr(config, section) if section else config, name)

    return Setting(kind, effect, default, attr=attr, **kw)


def _own(value, effect: str = "live", **kw) -> Setting:
    return Setting(type(value) if value is not None else str, effect, lambda config: value, **kw)


def _discord_id(value: str) -> bool:
    return value.isascii() and value.isdigit() and 15 <= len(value) <= 21       # a text: too long for JavaScript numbers


SETTINGS: dict[str, Setting] = {
    "mic_on": _own(True),
    "read_aloud": _own(True),
    "volume": _own(1.0, low=0.0, high=1.5),
    "speed": _own(1.0, low=0.7, high=1.4),
    "reply_language": _own("auto", choices=("auto", "ja", "en", "zh")),
    # the 3D model on the screen (characters that have one)
    "model_3d": _own(True),
    "model_scale": _own(1.0, low=0.5, high=2.0),          # drawn pixels per screen pixel
    "model_texture": _own(1024, choices=(512, 1024, 2048, 4096)),  # largest texture sent to the GPU
    "character": _at("character", str, "session", valid=is_character),
    "auto_memory": _own(True),
    "retention_days": _own(0, low=0, high=3650),
    "vad_threshold": _at("voice.vad_threshold", float, "loop", low=0.1, high=0.95),
    "vad_silence_ms": _at("voice.vad_silence_ms", int, "loop", low=150, high=1500),
    "barge_in": _at("voice.barge_in", bool, "loop"),
    "echo_cancel": _at("voice.echo_cancel", bool, "loop"),
    "speculate_llm": _at("voice.speculate_llm", bool, "loop"),
    "filler_after_ms": _at("voice.filler_after_ms", int, "loop", low=0, high=3000),
    "input_device": _at("voice.input_device", int, "loop", low=0, high=1000, optional=True),
    "output_device": _at("voice.output_device", int, "loop", low=0, high=1000, optional=True),
    "extract_idle_s": _at("memory.extract_idle_s", float, "loop", low=10, high=3600),
    "tts_variant": _at("voice.tts_variant", str, "voice"),
    "voice": Setting(str, "voice", lambda config: character_voice(config.character)),
    "asr_device": _at("voice.asr_device", str, "asr", choices=("sense", "gpu", "cpu")),
    "llm": _at("llm", str, "session"),
    "back_llm": _at("back_llm", str, "session"),
    "music_on": _at("music.enabled", bool, "live"),
    "music_launch": _at("music.launch_on_start", bool, "live"),      # used at the next start
    "discord_on": _at("discord.enabled", bool, "discord"),
    "discord_owner_id": _at("discord.owner_user_id", str, "discord", optional=True, valid=_discord_id),
    "discord_channel_id": _at("discord.channel_id", str, "discord", optional=True, valid=_discord_id),
    "summarize_over_tokens": _at("history.summarize_over_tokens", int, "session", low=600, high=8000),
    "history_max_tokens": _at("history.max_tokens", int, "session", low=800, high=12000),
}


class SettingError(ValueError):
    pass


def check(key: str, value: Any) -> Any:
    s = SETTINGS.get(key)
    if not s:
        raise SettingError(f"unknown setting {key}")
    if value is None:
        if s.optional:
            return None
        raise SettingError(f"{key} must not be empty")
    if s.kind is bool:
        if not isinstance(value, bool):
            raise SettingError(f"{key} must be true or false")
        return value
    if s.kind in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SettingError(f"{key} must be a number")
        value = s.kind(value)
        if (s.low is not None and value < s.low) or (s.high is not None and value > s.high):
            raise SettingError(f"{key} must be between {s.low} and {s.high}")
        if s.choices and value not in s.choices:
            raise SettingError(f"{key} must be one of {', '.join(map(str, s.choices))}")
        return value
    if not isinstance(value, str) or not value:
        raise SettingError(f"{key} must be text")
    if s.choices and value not in s.choices:
        raise SettingError(f"{key} must be one of {', '.join(s.choices)}")
    if s.valid and not s.valid(value):
        raise SettingError(f"{key}: unknown value {value}")
    return value


def _slot(key: str, character: str) -> str:
    """The name a setting is stored under while this character is in use."""
    return f"{key}@{character}" if key in PER_CHARACTER and character != "default" else key


class Settings:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.changed: dict[str, Any] = {}
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            for key, value in (raw.items() if isinstance(raw, dict) else []):
                name, at, _ = key.partition("@")
                if at and name not in PER_CHARACTER:
                    continue
                try:
                    if name == "llm" and value in ("gpt-6-luna", "gpt-6-luna-fast"):
                        value = "luna"
                    self.changed[key] = check(name, value)
                except SettingError:
                    pass                          # a stale or hand-edited entry falls back to the default

    def values(self, base: AppConfig) -> dict[str, Any]:
        """Every setting as it is now in effect."""
        character = self.changed.get("character", base.character)
        if character != base.character:                       # a configuration the choice is not laid over yet
            base = replace(base, character=character)
        return {key: self.changed[slot] if (slot := _slot(key, character)) in self.changed else s.default(base)
                for key, s in SETTINGS.items()}

    def update(self, patch: dict, base: AppConfig) -> set[str]:
        """Validate everything first, then store. Returns the effects needed for what actually changed."""
        clean = {key: check(key, value) for key, value in patch.items()}
        before = self.values(base)
        character = clean.get("character", before["character"])       # a voice chosen together with it is its own
        self.changed.update({_slot(key, character): value for key, value in clean.items()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.changed, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        return {SETTINGS[key].effect for key, value in clean.items() if before[key] != value}

    def apply(self, config: AppConfig) -> AppConfig:
        """Lay the stored values over a freshly loaded configuration."""
        for key, value in self.changed.items():
            attr = SETTINGS[key].attr if key in SETTINGS else None     # "<key>@<character>" lives only here
            if attr:
                section, name = attr.split(".") if "." in attr else (None, attr)
                setattr(getattr(config, section) if section else config, name, value)
        return config
