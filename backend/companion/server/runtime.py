"""The running application: one conversation, its voice workers and audio devices, and the events the screen
shows.

One "conversation thread" owns the listening loop, the microphone and the speaker. Everything else (API
requests, worker start-up) only sends it commands. Typing works while the voice models are still loading.
"""
from __future__ import annotations

import contextlib
import copy
import queue
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import services
from ..app import Session, SetupError, open_session
from ..chat.idle import IdleRunner
from ..config import ROOT, AppConfig, load_app_config
from ..discord_bot import DiscordChat, DiscordService
from ..metrics.gpu import GpuMonitor
from ..persona import LanguageState, PromptBuilder, padded_system
from ..llm.endpoints import llm_available
from ..llm.targets import llm_candidate
from ..voice.audio import DeviceWatcher, Microphone, PacedSpeaker, Speaker, refresh_portaudio
from ..voice.clients import AsrClient, TtsClient
from ..voice.loop import VoiceLoop
from ..voice.pipeline import VoicePipeline, VoiceTurn, make_fillers
from ..voice.tts_text import load_readings
from ..voice.vad import Segmenter, SileroProb
from . import voices as voice_lib
from .character import CharacterStore
from .settings import Settings

LEVEL_EVERY = 3            # microphone frames per level event (about 10 a second)
VRAM_EVERY_S = 5.0
BACKUP_CHECK_S = 3600.0


class Workers:
    """The ASR and TTS worker processes."""

    def __init__(self) -> None:
        self._asr = None
        self._tts = None

    def start_asr(self, cfg: dict):
        context = services.asr_worker(cfg)
        url = context.__enter__()
        self._asr = context
        return AsrClient(url)

    def start_tts(self, cfg: dict, variant: str, wav: Path):
        cfg = copy.deepcopy(cfg)
        cfg["tts"]["ref_audio"], cfg["tts"]["ref_text"] = str(wav), str(wav.with_suffix(".txt"))
        context = services.tts_worker(cfg, services.tts_variant(cfg, variant))
        url = context.__enter__()
        self._tts = context
        return TtsClient(url)

    def stop_tts(self) -> None:
        context, self._tts = self._tts, None
        if context:
            context.__exit__(None, None, None)

    def stop_asr(self) -> None:
        context, self._asr = self._asr, None
        if context:
            context.__exit__(None, None, None)

    def stop(self) -> None:
        self.stop_tts()
        self.stop_asr()


class Runtime:
    def __init__(self, data_dir: str | Path | None = None, config_path: str | Path | None = None,
                 publish: Callable[[dict], None] = lambda event: None, *, llm: str | None = None,
                 voice: bool = True, mic_allowed: bool = True, silent: bool = False,
                 session_factory: Callable[..., Session] = open_session, workers: Any = None,
                 mic_factory: Callable[..., Any] = Microphone, speaker_factory: Callable[..., Any] | None = None,
                 vad_factory: Callable[[], Any] = SileroProb,
                 music_factory: Callable[[], Any] | None = None,
                 music_launcher: Callable[[int], None] | None = None) -> None:
        """music_launcher(port) restarts the music player when the application starts; None (tests,
        trial runs) leaves the player alone."""
        self.config_path = config_path
        self.music_launcher = None
        self.publish = publish
        self.llm_override = llm
        self.voice_enabled = voice
        self.mic_allowed = mic_allowed
        self.silent = silent                        # play nothing (for testing), but take as long
        self.session_factory = session_factory
        self.workers = workers or Workers()
        self.mic_factory = mic_factory
        self.speaker_factory = speaker_factory or (PacedSpeaker if silent else Speaker)
        self.vad_factory = vad_factory
        base = load_app_config(config_path)
        self.data_dir = base.resolve_data_dir(data_dir)
        self.settings = Settings(self.data_dir / "settings.json")
        self.voices = voice_lib.VoiceLibrary(self.data_dir)
        self.config = self.settings.apply(base)
        self.config.voice_enabled = voice
        self.session: Session | None = None
        self.session_error: str | None = None
        self.voice_state = "off"                    # off | loading | ready | error | designing
        self.voice_error: str | None = None
        self.mic_error: str | None = None
        self.asr = None
        self.tts = None
        self._commands: queue.Queue = queue.Queue()
        self._voice_lock = threading.Lock()         # one start / restart / design at a time
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()
        self.loop: VoiceLoop | None = None
        self._idle: IdleRunner | None = None
        self._mic = None
        self._watcher: DeviceWatcher | None = None
        self._canceller = None
        self._fillers: tuple[Any, dict] = (None, {})
        self._vad = None
        self._last_status: dict | None = None
        self._frames = 0
        self._mouth_at = 0.0
        self.discord_chat = DiscordChat(lambda: self.session, lambda: self.settings.values(self.config),
                                        on_error=lambda message: self.publish({"type": "error", "message": message}))
        self.discord = DiscordService(self.discord_chat)

    @property
    def character(self) -> CharacterStore:
        """The files of the character in use (it can be changed in the settings)."""
        return CharacterStore(self.data_dir, self.config.character)

    # ---- life cycle --------------------------------------------------------------------------------
    def start(self) -> None:
        values = self.settings.values(self.config)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.call(self._open_session)
        if self.voice_enabled:
            self._background(self._start_voice)

    def close(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        self.discord.stop()                         # before the conversation (and its database) closes
        if self._thread:
            self._thread.join(timeout=30)
        with self._voice_lock:
            self.workers.stop()

    def call(self, task: Callable[[], Any], wait: bool = False, timeout: float = 120) -> Any:
        """Run task on the conversation thread."""
        done = threading.Event()
        box: dict = {}
        self._commands.put((task, done, box))
        if not wait:
            return None
        end = time.monotonic() + timeout
        while not done.wait(0.2):
            if self._closing.is_set() and not (self._thread and self._thread.is_alive()):
                raise RuntimeError("the application is closing")
            if time.monotonic() > end:
                raise TimeoutError("the conversation thread did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _background(self, task: Callable[[], None]) -> None:
        threading.Thread(target=task, daemon=True).start()

    # ---- conversation thread -----------------------------------------------------------------------
    def _run(self) -> None:
        vram_at, backup_at = 0.0, time.monotonic()
        gpu = GpuMonitor()
        try:
            while not self._closing.is_set():
                try:
                    self._step()
                    if self.session and time.monotonic() - backup_at >= BACKUP_CHECK_S:
                        backup_at = time.monotonic()
                        self._background(self.session.backup)   # a new day may have started
                    if time.monotonic() - vram_at >= VRAM_EVERY_S:
                        vram_at = time.monotonic()
                        used = gpu.used_mb() if gpu.available else None
                        if used is not None:
                            self.publish({"type": "vram", "used_mb": round(used),
                                          "total_mb": round(gpu.total_mb() or 0)})
                except Exception as e:              # never let one failure end the conversation
                    self.publish({"type": "error", "message": f"{type(e).__name__}: {e}"})
                    time.sleep(0.5)
        finally:
            self._shutdown()

    def _step(self) -> None:
        wait = 0.0 if self._mic else 0.02
        try:
            while True:
                task, done, box = self._commands.get(timeout=wait) if wait else self._commands.get_nowait()
                try:
                    box["value"] = task()
                except Exception as e:
                    box["error"] = e
                    self.publish({"type": "error", "message": f"{type(e).__name__}: {e}"})
                finally:
                    done.set()
                wait = 0.0
        except queue.Empty:
            pass
        if self._mic:
            self._listen()
        elif self.loop:
            self.loop.poll()
        if self.session and self.loop and not self.loop.active and self.session.engine.collect():
            self.publish({"type": "reload"})
        self._publish_status()

    def _listen(self) -> None:
        item = self._mic.read(0.03)
        if self._watcher and (self._watcher.changed() or not self._mic.active):
            self._reopen_audio()
            return
        if item is None:
            self.loop.poll()
            return
        frame, t = item
        if self._canceller:
            frame = self._canceller.process(frame)
        self._frames += 1
        if self._frames % LEVEL_EVERY == 0:
            rms = float(np.sqrt(np.mean(np.square(frame))))
            self.publish({"type": "level", "value": round(min(1.0, rms * 6), 3)})
        self.loop.feed(frame, t)
        if self.loop.active and self._idle:
            self._idle.cancel()

    def _reopen_audio(self) -> None:
        self.loop.close()
        self._close_mic()
        try:
            refresh_portaudio()
        except Exception as e:
            self.mic_error = f"{type(e).__name__}: {e}"
        self._open_mic()
        if self.loop:
            self.loop.reset()

    def _state(self) -> str:
        if self.loop:
            if self.loop.speaking:
                return "speaking"
            if self.loop.busy:
                return "thinking"
            if self.loop.segmenter.speaking:
                return "listening"
        return "idle"

    def status(self) -> dict:
        engine = self.session.engine if self.session else None
        delegation = engine.back_error if engine else None
        if engine and engine.back and engine.back.future:
            delegation = f"バック（{engine.back.manager.active}）: {engine.back.state}"
        return {"type": "status", "state": self._state(), "voice": self.voice_state,
                "delegation": delegation,
                "voice_error": self.voice_error, "mic": self._mic is not None, "mic_error": self.mic_error,
                "mic_allowed": self.mic_allowed, "error": self.session_error, "discord": self.discord.status(),
                "music": {"enabled": False, "connected": False, "playing": False, "artists": [], "name": ""}}

    def _publish_status(self) -> None:
        status = self.status()
        if status != self._last_status:
            self._last_status = status
            self.publish(status)

    # ---- building the parts (conversation thread) ---------------------------------------------------
    def _open_session(self) -> None:
        # nothing may still be answering with, or maintaining, the session that is about to close
        if self._idle:
            self._idle.wait()
            self._idle = None
        if self.loop:
            interrupted = self.loop.busy
            self.loop.close()
            self.loop = None
            if interrupted:
                self.publish({"type": "reload"})
        self._close_mic()
        old, self.session = self.session, None
        embedder = old.memory.embedder if old else None
        if old:
            self.discord_chat.detach()              # a Discord reply in progress finishes first
            old.close()
        try:
            kwargs: dict = {"data_dir": self.data_dir, "llm": self.llm_override}
            if embedder is not None:
                kwargs["embedder"] = embedder
            self.session = self.session_factory(self.config, **kwargs)
        except SetupError as e:
            self.session_error = str(e)
            return
        self.session_error = None
        self.session.engine.music = None
        self._apply_character()
        self._apply_language()
        self._purge_history()
        self._build()
        self.publish({"type": "reload"})
        self._background(self._apply_discord)

    def _apply_discord(self) -> None:
        """Start or stop the bot to match the settings (off the conversation thread: it can take a while)."""
        if self._closing.is_set() or not self.session:
            return
        values = self.settings.values(self.config)
        self.discord.apply(values["discord_on"], values["discord_owner_id"], values["discord_channel_id"])
        if self._closing.is_set():
            self.discord.stop()

    def _apply_character(self) -> None:
        engine = self.session.engine
        builder = PromptBuilder(self.character.load(), history_tokens=self.config.history.max_tokens)
        if llm_candidate(self.config.candidates(), self.llm_override or self.config.llm).get("pad_system"):
            builder.system = padded_system(builder)
        engine.builder = builder

    def _apply_language(self) -> None:
        fixed = self.settings.values(self.config)["reply_language"]
        engine = self.session.engine
        if fixed == "auto":
            engine.lang = LanguageState(allowed=self.config.languages, last=engine.lang.last)
        else:
            engine.lang = LanguageState(forced=fixed, allowed=(fixed,), last=fixed)

    def _purge_history(self) -> None:
        days = self.settings.values(self.config)["retention_days"]
        if days and self.session:
            limit = (self.session.store.now() - timedelta(days=days)).isoformat(timespec="seconds")
            if self.session.store.delete_history(before=limit, diaries=False):
                self.publish({"type": "reload"})

    def _build(self) -> None:
        """(Re)create the pipeline, speaker, listening loop and microphone from the current settings."""
        if self.loop:
            interrupted = self.loop.busy
            self.loop.close()
            if interrupted:
                self.publish({"type": "reload"})
        self.loop = None
        self._close_mic()
        if not self.session:
            return
        v = self.config.voice
        values = self.settings.values(self.config)
        ready = self.asr is not None and self.tts is not None
        listen = ready and values["mic_on"] and self.mic_allowed
        self._canceller = None
        if listen and v.barge_in and v.echo_cancel:
            from ..voice.aec import EchoCanceller

            self._canceller = EchoCanceller(warmup_s=v.echo_warmup_s)
        speaker = None
        if ready:
            speaker = self.speaker_factory(self.tts.sample_rate, on_played=self._played) if self.silent else \
                self.speaker_factory(self.tts.sample_rate, device=v.output_device, on_played=self._played)
        readings = self._readings()
        fillers = {}
        if ready and v.filler_after_ms:
            if self._fillers[0] is not self.tts:
                wanted = {k: v.fillers.get(k, []) for k in self.config.languages}
                self._fillers = (self.tts, make_fillers(self.tts, wanted, readings=readings))
            fillers = self._fillers[1]
        pipeline = VoicePipeline(self.session.engine, self.asr, self.tts if ready else None, speaker,
                                 self.config.languages, v.chunk_size,
                                 keep_warm_ms=v.warm_ms if ready else 0, speculate_llm=v.speculate_llm,
                                 readings=readings, fillers=fillers, filler_after_ms=v.filler_after_ms)
        pipeline.speed, pipeline.volume = values["speed"], values["volume"]
        pipeline.on_mood = lambda mood: self.publish({"type": "mood", "value": mood})
        if self._vad is None:
            self._vad = self.vad_factory()
        segmenter = Segmenter(self._vad, threshold=v.vad_threshold, silence_ms=v.vad_silence_ms,
                              min_speech_ms=v.min_speech_ms, max_s=v.max_utterance_s, speculate_ms=v.speculate_ms)
        canceller = self._canceller
        self.loop = VoiceLoop(
            pipeline, segmenter, merge_resumed=v.merge_resumed, barge_in=v.barge_in, barge_min_ms=v.barge_min_ms,
            tail_mute_ms=v.tail_mute_ms, barge_threshold=v.barge_threshold if canceller else None,
            barge_ready=(lambda: canceller.converged) if canceller else (lambda: True),
            on_user=self._on_user, on_reply=self._on_reply, on_turn=self._on_turn)
        # kept across rebuilds, so that one maintenance run cannot start next to another
        if self._idle is None:
            self._idle = IdleRunner(self.config.memory.extract_idle_s, self._maintain)
        self._idle.delay_s = self.config.memory.extract_idle_s
        self._idle.poke()
        if listen:
            self._open_mic()

    def _readings(self) -> dict:
        own = self.data_dir / "readings.yaml"
        if own.is_file():
            return load_readings(own)
        shared = self.config.voice.readings
        return load_readings(ROOT / shared) if shared else {}

    def _open_mic(self) -> None:
        try:
            mic = self.mic_factory(self.config.voice.input_device)
            mic.start()
        except Exception as e:
            self.mic_error = f"マイクを開けません: {type(e).__name__}: {e}"
            self._mic = None
            return
        self.mic_error = None
        self._mic = mic
        self._watcher = DeviceWatcher()

    def _close_mic(self) -> None:
        mic, self._mic = self._mic, None
        self._watcher = None
        if mic:
            with contextlib.suppress(Exception):
                mic.stop()

    def _shutdown(self) -> None:
        if self._idle:
            self._idle.cancel()
        if self.loop:
            self.loop.close()
        self._close_mic()
        session, self.session = self.session, None
        if session:
            self.discord_chat.detach()
            session.close()

    # ---- events from the loop (turn threads) --------------------------------------------------------
    def _on_user(self, text: str) -> None:
        running = self.loop._current if self.loop else None
        typed = bool(running and running.utterance is None)
        self.publish({"type": "user", "text": text, "source": "text" if typed else "voice"})

    def _on_reply(self, piece: str) -> None:
        self.publish({"type": "delta", "text": piece})

    def _on_turn(self, turn: VoiceTurn | None, error: Exception | None) -> None:
        if error:
            self.publish({"type": "error", "message": f"{type(error).__name__}: {error}"})
        if turn:
            self.publish({"type": "turn", "reply": turn.reply, "interrupted": turn.interrupted,
                          "retracted": turn.retracted, "error": turn.error, "lang": turn.lang,
                          "timings": turn.timings})
        else:
            self.publish({"type": "turn", "reply": "", "interrupted": False, "retracted": False,
                          "error": None, "lang": None, "timings": {}})
        if self._idle:
            self._idle.poke()

    def _played(self, samples: np.ndarray, sample_rate: int) -> None:
        if self._canceller:
            self._canceller.reference(samples, sample_rate)
        now = time.monotonic()
        if now - self._mouth_at >= 0.05:
            self._mouth_at = now
            rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
            # how loud the voice itself is: turning the volume down must not close the character's mouth
            volume = self.loop.pipeline.volume if self.loop else 1.0
            level = rms / volume if volume > 0.05 else rms
            self.publish({"type": "mouth", "value": round(min(1.0, level * 8), 3)})

    def _maintain(self) -> None:
        session = self.session
        if not session:
            return
        try:
            if self.settings.values(self.config)["auto_memory"]:
                session.maintain()
            else:
                session.summarizer.run_safely(session._summaries)
        except Exception as e:
            self.publish({"type": "error", "message": f"{type(e).__name__}: {e}"})
            return
        if session.last_error:
            self.publish({"type": "error", "message": session.last_error})
        self.publish({"type": "memory"})

    # ---- voice workers (loader threads) --------------------------------------------------------------
    def _voice_path(self) -> Path:
        chosen = self.settings.values(self.config)["voice"]
        try:
            return self.voices.get(chosen).wav
        except KeyError:
            return self.voices.get("default").wav

    def _set_voice_state(self, state: str, error: str | None = None) -> None:
        self.voice_state, self.voice_error = state, error

    def _start_voice(self) -> None:
        with self._voice_lock:
            self._load_voice()

    def _load_voice(self) -> None:
        """Start the workers that are not running. Call with _voice_lock held."""
        if self._closing.is_set():
            return
        self._set_voice_state("loading")
        try:
            cfg = self.config.workers()
            if self.asr is None:
                self.asr = self.workers.start_asr(cfg)
            if self.tts is None:
                self.tts = self.workers.start_tts(cfg, self.config.voice.tts_variant, self._voice_path())
        except Exception as e:
            self._set_voice_state("error", f"{type(e).__name__}: {e}")
            self.call(self._build)
            return
        if self._closing.is_set():
            self.workers.stop()
            return
        self.call(self._build, wait=True, timeout=300)
        self._set_voice_state("ready")

    def _stop_tts(self) -> None:
        """Take the voice offline on the conversation thread, then stop the process."""
        self.tts = None
        self.call(self._build, wait=True)
        self.workers.stop_tts()

    def restart_voice(self) -> None:
        def restart() -> None:
            with self._voice_lock:
                self._set_voice_state("loading")
                self._stop_tts()
            self._start_voice()

        if self.voice_enabled:
            self._set_voice_state("loading")
            self._background(restart)

    def restart_asr(self) -> None:
        """Load the speech recognition again (it moved between GPU and CPU). The TTS stays loaded."""
        def restart() -> None:
            with self._voice_lock:
                if self._closing.is_set():
                    return
                self._set_voice_state("loading")
                self.asr = None
                self.call(self._build, wait=True)          # stop listening before the process goes
                self.workers.stop_asr()
                self._load_voice()

        if self.voice_enabled:
            self._set_voice_state("loading")
            self._background(restart)

    def design_voice(self, instruct: str, text: str, language: str, count: int) -> str:
        """Make candidate voices in the background. The TTS is unavailable meanwhile (GPU memory)."""
        if self.voice_state in ("loading", "designing"):
            raise ValueError("音声の準備中です。少し待ってからやり直してください")
        if not instruct.strip() or not text.strip() or not 1 <= count <= 8:
            raise ValueError("声の説明と読み上げる文を入れ、候補の数は1〜8にしてください")
        folder = self.voices.new_candidate_folder()
        had_voice = self.voice_enabled
        self._set_voice_state("designing")

        def job() -> None:
            error = None
            with self._voice_lock:
                try:
                    if had_voice:
                        self._stop_tts()
                    voice_lib.design(folder, instruct.strip(), text.strip(), language, count)
                except Exception as e:
                    error = str(e)
                self._set_voice_state("off")
            self.publish({"type": "voices", "folder": folder.name, "error": error})
            if had_voice:
                self._start_voice()

        self._background(job)
        return folder.name

    # ---- requests from the screen -------------------------------------------------------------------
    def send_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return

        def submit() -> None:
            if not self.loop:
                raise RuntimeError(self.session_error or "会話の準備ができていません")
            self._idle.cancel()
            self.loop.submit_text(text, speak=self.settings.values(self.config)["read_aloud"])
            self.loop.poll()

        self.call(submit)

    def stop_reply(self) -> None:
        self.call(lambda: self.loop and self.loop.interrupt())

    def abort_reply(self) -> None:
        """Stop the current reply and return once it has finished writing to the history."""
        def abort() -> None:
            if self.loop:
                self.loop.close()
            if self.session and self.session.engine.back:
                self.session.engine.back.discard = True

        self.call(abort, wait=True)

    def update_settings(self, patch: dict) -> dict:
        values = self.settings.values(self.config)
        for key in ("llm", "back_llm"):
            if key not in patch or (key == "back_llm" and patch[key] == "off"):
                continue
            candidate = llm_candidate(self.config.candidates(), patch[key])
            if candidate["backend"] == "local" and (reason := llm_available(candidate)):
                raise ValueError(reason)
        if self.session and self.session.engine.back and self.session.engine.back.future:
            if any(key in patch and patch[key] != values[key] for key in ("llm", "back_llm", "character")):
                raise ValueError("バックの処理が完了してから変更してください")
        if "tts_variant" in patch:
            services.tts_variant(self.config.workers(), patch["tts_variant"])
        if "voice" in patch:
            self.voices.get(patch["voice"])
        effects = self.settings.update(patch, self.config)
        changed = {k for k, v in patch.items() if values[k] != v}
        self.config = self.settings.apply(load_app_config(self.config_path))
        self.config.voice_enabled = self.voice_enabled
        if self.settings.values(self.config)["voice"] != values["voice"]:
            effects.add("voice")                                  # e.g. the new character has its own voice
        if "session" in effects:
            self.llm_override = None if "llm" in changed else self.llm_override
            self.call(self._open_session, wait=True)
        elif "loop" in effects:
            self.call(self._build, wait=True)
        if "asr" in effects:
            self.restart_asr()
        if "voice" in effects:
            self.restart_voice()
        if "discord" in effects:
            self._background(self._apply_discord)
        self.call(self._apply_live, wait=True)
        return self.settings.values(self.config)

    def _apply_live(self) -> None:
        if not (self.session and self.loop):
            return
        values = self.settings.values(self.config)
        self.loop.pipeline.speed, self.loop.pipeline.volume = values["speed"], values["volume"]
        self._apply_language()
        self._purge_history()
        wanted = values["mic_on"] and self.mic_allowed and self.asr is not None and self.tts is not None
        if wanted != (self._mic is not None):
            self._build()

    def reload_character(self) -> None:
        self.call(lambda: self.session and self._apply_character(), wait=True)

    def reload_readings(self) -> None:
        self.call(self._build, wait=True)
