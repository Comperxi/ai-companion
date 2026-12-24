"""Application settings (config/app.yaml) and where user data lives."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .llm.config import load_config

ROOT = Path(__file__).resolve().parents[2]
APP_CONFIG = ROOT / "config" / "app.yaml"


@dataclass
class HistoryConfig:
    summarize_over_tokens: int = 1800
    keep_recent_tokens: int = 900
    max_tokens: int = 2400


@dataclass
class MemoryConfig:
    embedding_model: str = "intfloat/multilingual-e5-small"
    extract_idle_s: float = 60.0
    extract_batch: int = 20
    top_k: int = 5
    always_tokens: int = 200
    min_similarity: float = 0.0
    merge_similarity: float = 0.82


@dataclass
class VoiceConfig:
    worker_config: str = "config/phase0.yaml"
    tts_variant: str = "1.7b-torch"
    asr_device: str = "sense"               # "sense" | "gpu" | "cpu" (asr.devices in the worker config)
    chunk_size: int = 2
    vad_threshold: float = 0.5
    vad_silence_ms: int = 300
    min_speech_ms: int = 250
    max_utterance_s: float = 30.0
    tail_mute_ms: int = 200
    speculate_ms: int = 96
    speculate_llm: bool = True
    keep_warm_ms: int = 750
    merge_resumed: bool = True
    barge_in: bool = False
    barge_min_ms: int = 250
    echo_cancel: bool = True
    echo_warmup_s: float = 5.0
    barge_threshold: float = 0.7
    filler_after_ms: int = 0
    fillers: dict = field(default_factory=lambda: {"ja": ["んー。", "ん。"], "en": ["Hmm."]})
    readings: str | None = "config/readings.yaml"
    input_device: int | None = None
    output_device: int | None = None

    @property
    def warm_ms(self) -> int:
        """How often to send the recogniser silence while listening. On the CPU this does not keep the GPU
        awake, and a request takes long enough to hold up the real one, so it is off."""
        return 0 if self.asr_device != "gpu" else self.keep_warm_ms


@dataclass
class DiscordConfig:
    """Text chat through a Discord bot (docs/discord.md). The token comes from DISCORD_BOT_TOKEN only."""

    enabled: bool = False
    owner_user_id: str | None = None        # the only person answered
    channel_id: str | None = None           # one server channel answered besides direct messages


@dataclass
class MusicConfig:
    """Music played by the NetEase Cloud Music PC client (docs/phase9_music.md). The client is started with
    scripts/launch_ncm.ps1, which opens its control port on this PC only."""

    enabled: bool = True
    launch_on_start: bool = False
    port: int = 9222
    poll_s: float = 3.0                     # how often the player is asked what it is playing
    wait_s: float = 15.0                    # how long a reply waits for a command before saying it is under way


@dataclass
class AppConfig:
    llm: str = "nemotron"
    back_llm: str = "off"
    voice_enabled: bool = False
    llm_config: str = "config/llm.yaml"
    character: str = "default"
    languages: tuple[str, ...] = ("ja", "en")
    data_dir: str | None = None
    history: HistoryConfig = field(default_factory=HistoryConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    discord: DiscordConfig = field(default_factory=DiscordConfig)
    music: MusicConfig = field(default_factory=MusicConfig)

    def workers(self) -> dict:
        """The file that holds the asr / tts worker settings, with the chosen ASR device laid over it."""
        cfg = yaml.safe_load((ROOT / self.voice.worker_config).read_text(encoding="utf-8"))
        chosen = (cfg["asr"].get("devices") or {}).get(self.voice.asr_device)
        if chosen:
            cfg["asr"] = {**cfg["asr"], **chosen,
                          "env": {**(cfg["asr"].get("env") or {}), **(chosen.get("env") or {})}}
        return cfg

    def candidates(self) -> dict:
        candidates = load_config(ROOT / self.llm_config)
        if self.voice_enabled:
            for model in candidates["llm"]["candidates"]:
                if "voice_ngl" in model:
                    model["ngl"] = model["voice_ngl"]
        return candidates

    def resolve_data_dir(self, override: str | Path | None = None) -> Path:
        chosen = override or self.data_dir
        if chosen:
            return Path(chosen).expanduser().resolve()
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / ".config"
        return base / "AICompanion"


def load_app_config(path: str | Path | None = None) -> AppConfig:
    raw = yaml.safe_load(Path(path or APP_CONFIG).read_text(encoding="utf-8")) or {}
    models = load_config(ROOT / raw.get("llm_config", "config/llm.yaml"))
    raw.setdefault("llm", models["active"])
    raw.setdefault("back_llm", models["back"] or "off")
    history = HistoryConfig(**(raw.pop("history", None) or {}))
    memory = MemoryConfig(**(raw.pop("memory", None) or {}))
    voice = VoiceConfig(**(raw.pop("voice", None) or {}))
    languages = tuple(raw.pop("languages", None) or ("ja", "en"))
    chat = raw.pop("discord", None) or {}
    for key in ("owner_user_id", "channel_id"):             # YAML reads a bare ID as a number
        chat[key] = str(chat[key]) if chat.get(key) else None
    music = MusicConfig(**(raw.pop("music", None) or {}))
    return AppConfig(languages=languages, history=history, memory=memory, voice=voice,
                     discord=DiscordConfig(**chat), music=music, **raw)
