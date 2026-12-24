"""Text chat in the terminal.

  uv run python -m companion.cli
  uv run python -m companion.cli --data-dir data/trial --debug      # separate data, show timings and memories
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable

from .app import Session, SetupError, open_session
from .chat import TurnResult
from .chat.idle import IdleRunner
from .config import load_app_config

HELP = """コマンド
  /memories      覚えていることの一覧
  /forget <番号>  その記憶を削除
  /debug         所要時間と使った記憶の表示を切り替える
  /help          この説明
  /exit          終了（Ctrl+Z → Enter でも可）"""

Out = Callable[..., None]


def _print(text: str = "", end: str = "\n") -> None:
    print(text, end=end, flush=True)


def format_memories(session: Session) -> str:
    memories = session.store.memories()
    if not memories:
        return "覚えていることはまだありません。"
    lines = []
    for m in memories:
        due = f"（{m.due_date}）" if m.due_date else ""
        lines.append(f"{m.id:4d}  [{m.kind} {m.importance}] {m.content}{due}")
    return "\n".join(lines)


def command(session: Session, line: str, state: dict, out: Out) -> bool:
    """Handle a /command. Returns False when the session should end."""
    name, _, arg = line.partition(" ")
    if name in ("/exit", "/quit"):
        return False
    if name == "/help":
        out(HELP)
    elif name == "/debug":
        state["debug"] = not state["debug"]
        out(f"デバッグ表示: {'オン' if state['debug'] else 'オフ'}")
    elif name == "/memories":
        out(format_memories(session))
    elif name == "/forget":
        if not arg.strip().isdigit():
            out("使い方: /forget <番号>（番号は /memories で確認）")
        elif session.store.delete_memory(int(arg)):
            out(f"{int(arg)} 番の記憶を削除しました。")
        else:
            out(f"{int(arg)} 番の記憶はありません。")
    else:
        out(f"知らないコマンドです: {name}（/help で一覧）")
    return True


def show_turn(session: Session, text: str, state: dict, out: Out) -> TurnResult:
    result = None
    started = False
    for item in session.engine.stream(text):
        if isinstance(item, TurnResult):
            result = item
            continue
        if not started:
            out("  AI: ", end="")
            started = True
        out(item, end="")
    assert result is not None
    if started:
        out()
    if result.note:
        out(f"  （{result.note}）")
    if result.error:
        out(f"  （返答できませんでした: {result.error}）" if result.error != "interrupted" else "  （中断しました）")
    if state["debug"]:
        out("  " + " / ".join(f"{k} {v:.0f}" for k, v in result.timings.items()) + f" / lang {result.lang}")
        for m in result.memories:
            out(f"    記憶: {m}")
    return result


def run(session: Session, read: Callable[[str], str] = input, out: Out = _print, debug: bool = False) -> None:
    state = {"debug": debug}
    out(f"データ: {session.data_dir}  LLM: {session.model.name}  （/help でコマンド一覧）")
    for m in session.engine.recent(4):
        out(("あなた: " if m.role == "user" else "  AI: ") + m.content)
    idle = IdleRunner(session.config.memory.extract_idle_s, session.maintain)
    idle.poke()                                   # picks up anything the last session left unprocessed
    try:
        while True:
            try:
                line = read("あなた: ").strip()
            except (EOFError, KeyboardInterrupt):
                out()
                break
            idle.cancel()
            answer = session.engine.collect()
            if answer:
                out(f"AI: {answer}")
            if line.startswith("/") and not line.startswith("/task "):
                if not command(session, line, state, out):
                    break
            elif line:
                show_turn(session, line, state, out)
                if state["debug"] and session.last_error:
                    out(f"    裏の処理でエラー: {session.last_error}")
            idle.poke()
    finally:
        idle.cancel()
    finish(session, out)


def finish(session: Session, out: Out) -> None:
    """Extract memories from what is left before quitting (and any summary or diary that is due)."""
    announce = bool(session.store.unextracted(1))
    if announce:
        out("会話を記憶に整理しています…（Ctrl+C で中止。残りは次回行います）")
    before = {m.id for m in session.store.memories()}
    try:
        session.wait()
        session.maintain()
    except KeyboardInterrupt:
        out("中止しました。")
        return
    if session.last_error:
        out(f"整理できませんでした（次回やり直します）: {session.last_error}")
    elif announce:
        new = len({m.id for m in session.store.memories()} - before)
        out(f"整理が終わりました（新しい記憶 {new} 件）。")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AIコンパニオン（テキスト会話）")
    ap.add_argument("--data-dir", help="会話と記憶の保存先（既定: %%APPDATA%%\\AICompanion）")
    ap.add_argument("--llm", help="config/llm.yaml の候補名")
    ap.add_argument("--config", help="アプリ設定ファイル（既定: config/app.yaml）")
    ap.add_argument("--debug", action="store_true", help="所要時間と使った記憶を表示")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr) if sys.stdin.isatty() else (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        session = open_session(load_app_config(args.config), data_dir=args.data_dir, llm=args.llm)
    except SetupError as e:
        _print(f"起動できません: {e}")
        return 1
    try:
        run(session, debug=args.debug)
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
