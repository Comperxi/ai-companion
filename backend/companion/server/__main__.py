"""Start the backend of the GUI.

  uv run python -m companion.server                      # http://127.0.0.1:18765
  uv run python -m companion.server --data-dir data/trial --open
  uv run python -m companion.server --no-voice           # text only (no GPU models)

The token that protects the API comes from COMPANION_TOKEN, or a new one is made for each run. It is written
to <data dir>/server.json (removed on exit) for the desktop shell, and the browser address carries it after
"#", which browsers do not send to servers.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import sys
import threading
import webbrowser

import uvicorn


from .api import Hub, create_app
from .runtime import Runtime


def _free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _music_launcher(args: argparse.Namespace):
    """The music player is restarted only for real use: not in a silent trial run."""
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AIコンパニオン（画面用の本体）")
    ap.add_argument("--port", type=int, default=18765)         # not 8765: Anki's AnkiConnect listens there
    ap.add_argument("--data-dir", help="会話と記憶の保存先（既定: %%APPDATA%%\\AICompanion）")
    ap.add_argument("--llm", help="config/llm.yaml の候補名")
    ap.add_argument("--no-voice", action="store_true", help="音声のモデルを読み込まない")
    ap.add_argument("--no-mic", action="store_true", help="マイクを開かない")
    ap.add_argument("--silent", action="store_true",
                    help="音を鳴らさない（動作確認用。網易雲音楽も起動し直さない）")
    ap.add_argument("--open", action="store_true", help="ブラウザで画面を開く")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if stream:
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not _free(args.port):
        print(f"起動できません: 127.0.0.1:{args.port} は他のプログラムか起動済みの本体が使っています（--port で変えられます）")
        return 1
    token = os.environ.get("COMPANION_TOKEN") or secrets.token_urlsafe(24)
    hub = Hub()
    runtime = Runtime(args.data_dir, publish=hub.publish, llm=args.llm, voice=not args.no_voice,
                      mic_allowed=not args.no_mic, silent=args.silent, music_launcher=_music_launcher(args))
    server: uvicorn.Server | None = None

    def quit_() -> None:                       # the desktop window was closed
        if server:
            server.should_exit = True

    app = create_app(runtime, hub, token, args.port, on_quit=quit_)
    runtime.data_dir.mkdir(parents=True, exist_ok=True)
    info = runtime.data_dir / "server.json"
    info.write_text(json.dumps({"port": args.port, "token": token, "pid": os.getpid()}), encoding="utf-8")
    url = f"http://127.0.0.1:{args.port}/#t={token}"
    print(f"画面: {url}", flush=True)
    if args.open:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    runtime.start()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning",
                                           ws_max_size=1 << 20))
    try:
        server.run()
    finally:
        runtime.close()
        info.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
