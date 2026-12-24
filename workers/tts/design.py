"""Design voice candidates with Qwen3-TTS VoiceDesign (run by the app in this environment).

  uv run --project workers/tts python workers/tts/design.py --folder DIR --language Japanese --n 3

DIR holds instruct.txt (the description of the voice) and text.txt (what each candidate says);
cand_N.wav / cand_N.txt are written next to them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_qwen3_tts import FasterQwen3TTS

import qwen_tts_fix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--language", default="Japanese")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    args = ap.parse_args()
    folder = Path(args.folder)
    instruct = (folder / "instruct.txt").read_text(encoding="utf-8").strip()
    text = (folder / "text.txt").read_text(encoding="utf-8").strip()
    qwen_tts_fix.apply()
    model = FasterQwen3TTS.from_pretrained(args.model)
    for i in range(args.n):
        audio_list, sr = model.generate_voice_design(text=text, language=args.language, instruct=instruct)
        audio = np.asarray(audio_list[0], dtype=np.float32).reshape(-1)
        sf.write(folder / f"cand_{i}.wav", audio, sr)
        (folder / f"cand_{i}.txt").write_text(text, encoding="utf-8")
        print(f"cand_{i}.wav {len(audio) / sr:.1f}s", flush=True)


if __name__ == "__main__":
    main()
