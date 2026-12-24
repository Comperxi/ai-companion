"""Talk with the companion.

  uv run python -m companion.voice_cli                      # microphone and speaker (Windows defaults)
  uv run python -m companion.voice_cli --data-dir data/trial --debug
  uv run python -m companion.voice_cli --list-devices
  uv run python -m companion.voice_cli --wav a.wav b.wav --out data/voice_out    # files instead of devices

Speaking again before the reply is audible joins the two into one turn. With --barge-in, speaking while the
companion talks stops it (headphones, or echo cancellation that has been checked). Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

from . import services
from .app import Session, SetupError, open_session
from .chat.idle import IdleRunner
from .cli import _print, finish
from .config import ROOT, AppConfig, load_app_config
from .persona.loader import character_voice
from .server.voices import VoiceLibrary
from .voice.audio import DeviceWatcher, FileSpeaker, Microphone, Speaker, refresh_portaudio
from .voice.clients import AsrClient, TtsClient
from .voice.loop import VoiceLoop
from .voice.pipeline import VoicePipeline, VoiceTurn, make_fillers
from .voice.tts_text import load_readings
from .voice.vad import FRAME, SAMPLE_RATE, Segmenter, SileroProb, Utterance


def make_segmenter(config: AppConfig, prob=None) -> Segmenter:
    v = config.voice
    return Segmenter(prob or SileroProb(), threshold=v.vad_threshold, silence_ms=v.vad_silence_ms,
                     min_speech_ms=v.min_speech_ms, max_s=v.max_utterance_s, speculate_ms=v.speculate_ms)


def use_character_voice(cfg: dict, config: AppConfig, data_dir: str | Path | None = None) -> dict:
    """The worker settings with the character's own voice as the reference, if that voice is on this PC."""
    wanted = character_voice(config.character)
    if wanted != "default":
        try:
            wav = VoiceLibrary(config.resolve_data_dir(data_dir)).get(wanted).wav
        except KeyError:
            _print(f"（声 {wanted} が見つからないため、既定の声を使います）")
        else:
            cfg["tts"]["ref_audio"], cfg["tts"]["ref_text"] = str(wav), str(wav.with_suffix(".txt"))
    return cfg


@contextlib.contextmanager
def workers(config: AppConfig) -> Iterator[tuple[AsrClient, TtsClient]]:
    cfg = use_character_voice(config.workers(), config)
    variant = services.tts_variant(cfg, config.voice.tts_variant)
    with services.asr_worker(cfg) as asr_url, services.tts_worker(cfg, variant) as tts_url:
        yield AsrClient(asr_url), TtsClient(tts_url)


def file_utterances(path: Path, segmenter: Segmenter, realtime: bool = True,
                    on_frame: Callable[[Segmenter], None] = lambda s: None) -> Iterator[Utterance]:
    """Feed a wav file through the VAD as if it came from the microphone (followed by 1 s of silence)."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = int(len(audio) * SAMPLE_RATE / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    audio = np.concatenate([audio, np.zeros(SAMPLE_RATE, np.float32)])
    segmenter.reset()
    start = time.perf_counter()
    for i in range(len(audio) // FRAME):
        due = start + (i + 1) * FRAME / SAMPLE_RATE
        if realtime and (wait := due - time.perf_counter()) > 0:
            time.sleep(wait)
        utterance = segmenter.feed(audio[i * FRAME:(i + 1) * FRAME], time.perf_counter())
        on_frame(segmenter)
        if utterance:
            yield utterance
            return                                    # one file is one turn


def make_pipeline(config: AppConfig, session: Session, asr, tts, speaker) -> VoicePipeline:
    v = config.voice
    readings = load_readings(ROOT / v.readings) if v.readings else {}
    fillers = {}
    if v.filler_after_ms:
        wanted = {k: v.fillers.get(k, []) for k in config.languages}
        fillers = make_fillers(tts, wanted, readings=readings)
    return VoicePipeline(session.engine, asr, tts, speaker, config.languages, v.chunk_size,
                         keep_warm_ms=v.warm_ms, speculate_llm=v.speculate_llm, readings=readings,
                         fillers=fillers, filler_after_ms=v.filler_after_ms)


class Console:
    """Prints a conversation as it happens; the callbacks come from the turn's thread."""

    def __init__(self, debug: bool) -> None:
        self.debug = debug
        self._replying = False

    def user(self, text: str) -> None:
        self._end_line()
        _print(f"あなた: {text}")

    def reply(self, piece: str) -> None:
        if not self._replying:
            _print("  AI: ", end="")
            self._replying = True
        _print(piece, end="")

    def turn(self, turn: VoiceTurn | None, error: Exception | None = None) -> None:
        self._end_line()
        if error:                                     # e.g. a worker stopped answering
            _print(f"（この発話は処理できませんでした: {type(error).__name__}: {error}）")
        if not turn:
            return
        if turn.interrupted:
            _print(f"  （中断。聞こえたところまで: {turn.reply}）" if turn.heard else "  （続きを聞いています）")
        if turn.error:
            _print(f"  （エラー: {turn.error}）")
        if self.debug:
            _print("  " + " / ".join(f"{k} {v:.0f}" for k, v in turn.timings.items()) + f" / lang {turn.lang}")

    def _end_line(self) -> None:
        if self._replying:
            _print()
            self._replying = False


def listen(session: Session, pipeline: VoicePipeline, config: AppConfig, console: Console,
           canceller=None) -> None:
    v = config.voice
    mic = Microphone(v.input_device)
    watcher = DeviceWatcher()
    idle = IdleRunner(config.memory.extract_idle_s, session.maintain)

    def done(turn: VoiceTurn | None, error: Exception | None) -> None:
        console.turn(turn, error)
        idle.poke()

    loop = VoiceLoop(pipeline, make_segmenter(config), merge_resumed=v.merge_resumed, barge_in=v.barge_in,
                     barge_min_ms=v.barge_min_ms, tail_mute_ms=v.tail_mute_ms, on_user=console.user,
                     on_reply=console.reply, on_turn=done,
                     barge_threshold=v.barge_threshold if canceller else None,
                     barge_ready=(lambda: canceller.converged) if canceller else (lambda: True))
    mic.start()
    idle.poke()
    _print("どうぞ、話しかけてください。（終了は Ctrl+C）")
    try:
        while True:
            item = mic.read()
            if not loop.active:
                answer = session.engine.collect()
                if answer:
                    _print(f"AI: {answer}")
            if watcher.changed() or not mic.active:           # the default device was switched or unplugged
                loop.close()
                mic.stop()
                try:
                    refresh_portaudio()
                    mic.start()
                    loop.reset()
                    _print("（音声デバイスを開き直しました）")
                except Exception as e:
                    _print(f"（マイクを開けません。接続を確認してください: {e}）")
                    time.sleep(2)
                continue
            if item is None:
                loop.poll()
                continue
            frame, t = item
            if canceller:
                frame = canceller.process(frame)
            loop.feed(frame, t)
            if loop.active:
                idle.cancel()
    except KeyboardInterrupt:
        _print()
    finally:
        idle.cancel()
        loop.close()
        mic.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AIコンパニオン（音声会話）")
    ap.add_argument("--data-dir", help="会話と記憶の保存先（既定: %%APPDATA%%\\AICompanion）")
    ap.add_argument("--llm", help="config/llm.yaml の候補名")
    ap.add_argument("--config", help="アプリ設定ファイル（既定: config/app.yaml）")
    ap.add_argument("--wav", nargs="+", help="マイクの代わりに使う音声ファイル（1ファイル＝1回の発話）")
    ap.add_argument("--out", help="--wav のとき、返答の音声を書き出すフォルダ")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--debug", action="store_true", help="所要時間を表示")
    ap.add_argument("--barge-in", action="store_true", help="返答の再生中に話すと止める（ヘッドホン推奨）")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if args.list_devices:
        import sounddevice as sd

        _print(str(sd.query_devices()))
        return 0
    config = load_app_config(args.config)
    if args.barge_in:
        config.voice.barge_in = True
    try:
        config.voice_enabled = True
        session = open_session(config, data_dir=args.data_dir, llm=args.llm)
    except SetupError as e:
        _print(f"起動できません: {e}")
        return 1
    try:
        _print("音声のモデルを読み込んでいます…（1分ほどかかります）")
        with workers(config) as (asr, tts):
            canceller = None
            if not args.wav and config.voice.barge_in and config.voice.echo_cancel:
                from .voice.aec import EchoCanceller

                canceller = EchoCanceller(warmup_s=config.voice.echo_warmup_s)
            speaker = (FileSpeaker(tts.sample_rate, Path(args.out) if args.out else None) if args.wav
                       else Speaker(tts.sample_rate, config.voice.output_device,
                                    on_played=canceller.reference if canceller else None))
            pipeline = make_pipeline(config, session, asr, tts, speaker)
            console = Console(args.debug)
            if args.wav:
                segmenter = make_segmenter(config)
                for path in args.wav:
                    for utterance in file_utterances(Path(path), segmenter, on_frame=pipeline.listening):
                        console.turn(pipeline.handle(utterance, on_user=console.user, on_reply=console.reply))
            else:
                listen(session, pipeline, config, console, canceller)
            finish(session, _print)
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
