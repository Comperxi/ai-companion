"""REST and WebSocket interface for the screen. Local only.

Anything that reads or changes the conversation needs the run's token. The Host header is checked on every
request and the Origin on the WebSocket and on cross-origin calls, so that web pages open in a browser cannot
talk to this server (including by DNS rebinding).
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import ROOT
from ..memory.extract import KINDS
from ..persona import detect_lang
from ..persona.loader import list_characters
from ..voice.tts_text import load_readings
from .runtime import Runtime
from .settings import SettingError

FRONTEND = ROOT / "frontend" / "dist"
APP_ORIGINS = ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost",
               "http://localhost:1420", "http://127.0.0.1:1420")
_DROPPABLE = ("level", "mouth", "vram")


class Hub:
    """Events from any thread to every connected screen."""

    def __init__(self) -> None:
        self._clients: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()

    def publish(self, event: dict) -> None:
        for loop, q in list(self._clients):
            def put(q=q) -> None:
                if event.get("type") in _DROPPABLE and q.qsize() > 50:
                    return                            # a slow screen misses meters, never words
                q.put_nowait(event)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(put)

    @contextlib.contextmanager
    def subscribe(self):
        entry = (asyncio.get_running_loop(), asyncio.Queue())
        self._clients.add(entry)
        try:
            yield entry[1]
        finally:
            self._clients.discard(entry)


class SettingsPatch(BaseModel):
    values: dict


class MemoryIn(BaseModel):
    content: str
    kind: str
    importance: int = 3
    due_date: str | None = None


class CharacterIn(BaseModel):
    name: str = ""
    user_address: str = ""
    system: str
    examples: dict[str, str] = {}


class DesignIn(BaseModel):
    instruct: str
    text: str
    language: str = "Japanese"
    count: int = 3


class SaveVoiceIn(BaseModel):
    id: str
    name: str


class TextIn(BaseModel):
    text: str


class MusicControlIn(BaseModel):
    action: Literal["pause", "resume", "next"]       # the buttons on the bar of the playing song


def create_app(runtime: Runtime, hub: Hub, token: str, port: int, frontend: Path = FRONTEND,
               extra_hosts: tuple[str, ...] = (), on_quit: Callable[[], None] | None = None) -> FastAPI:
    app = FastAPI(title="AI Companion", docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", *extra_hosts}
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}", *APP_ORIGINS}
    app.add_middleware(CORSMiddleware, allow_origins=sorted(origins), allow_methods=["*"],
                       allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host") not in hosts:
            return JSONResponse({"detail": "unexpected host"}, status_code=403)
        return await call_next(request)

    def authorised(request: Request) -> None:
        given = request.headers.get("authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "token required")

    def session():
        if not runtime.session:
            raise HTTPException(503, runtime.session_error or "準備中です")
        return runtime.session

    def bad(call):
        try:
            return call()
        except (ValueError, SettingError) as e:
            raise HTTPException(400, str(e)) from None
        except KeyError as e:
            raise HTTPException(404, str(e.args[0] if e.args else e)) from None

    guard = [Depends(authorised)]

    @app.post("/api/quit", dependencies=guard)
    def quit_():
        if on_quit:
            on_quit()
        return {"ok": bool(on_quit)}

    # ---- conversation --------------------------------------------------------------------------------
    @app.get("/api/status", dependencies=guard)
    def status():
        return runtime.status()

    @app.get("/api/history", dependencies=guard)
    def history(limit: int = 200):
        return [vars(m) for m in session().store.last_messages(max(1, min(limit, 2000)))]

    @app.post("/api/text", dependencies=guard)
    def text(body: TextIn):
        session()
        bad(lambda: runtime.send_text(body.text))
        return {}

    @app.post("/api/stop", dependencies=guard)
    def stop():
        runtime.stop_reply()
        return {}

    @app.post("/api/voice/restart", dependencies=guard)
    def restart_voice():
        if runtime.voice_state in ("loading", "designing"):
            raise HTTPException(409, "音声の準備中です")
        runtime.restart_voice()
        return {}

    @app.get("/api/latency", dependencies=guard)
    def latency(limit: int = 10):
        return session().store.turn_logs()[-max(1, min(limit, 100)):]


    # ---- settings ------------------------------------------------------------------------------------
    @app.get("/api/settings", dependencies=guard)
    def get_settings():
        import sounddevice as sd

        devices = {"input": [], "output": []}
        with contextlib.suppress(Exception):
            wasapi = next(i for i, a in enumerate(sd.query_hostapis()) if "WASAPI" in a["name"])
            for i, d in enumerate(sd.query_devices()):
                if d["hostapi"] == wasapi:
                    for kind in ("input", "output"):
                        if d[f"max_{kind}_channels"]:
                            devices[kind].append({"id": i, "name": d["name"]})
        workers = runtime.config.workers()              # asr: with the chosen device laid over it
        candidates = runtime.config.candidates()["llm"]["candidates"]
        tts = workers["tts"]
        models = {"asr": workers["asr"], "tts_variants": tts["variants"],
                  "embedding": runtime.config.memory.embedding_model,
                  "llm": [{"name": c["name"], "backend": c.get("backend", "llama"), "model": c.get("model") or
                           c.get("file") or c["name"]} for c in candidates]}
        return {"values": runtime.settings.values(runtime.config), "devices": devices, "models": models,
                "data_dir": str(runtime.data_dir), "characters": list_characters()}

    @app.patch("/api/settings", dependencies=guard)
    def patch_settings(body: SettingsPatch):
        return {"values": bad(lambda: runtime.update_settings(body.values))}

    # ---- memories ------------------------------------------------------------------------------------
    @app.get("/api/memories", dependencies=guard)
    def memories(q: str = ""):
        found = session().store.memories()
        if q.strip():
            found = [m for m in found if q.strip().lower() in m.content.lower()]
        return {"memories": [vars(m) for m in found], "kinds": list(KINDS)}

    def checked(body: MemoryIn) -> MemoryIn:
        body.content = body.content.strip()
        body.due_date = (body.due_date or "").strip() or None
        if not body.content:
            raise HTTPException(400, "内容が空です")
        if body.kind not in (*KINDS, "diary"):
            raise HTTPException(400, "種類が正しくありません")
        if not 1 <= body.importance <= 5:
            raise HTTPException(400, "重要度は1〜5です")
        if body.due_date:
            try:
                datetime.strptime(body.due_date, "%Y-%m-%d")
            except ValueError:
                raise HTTPException(400, "期日は 2026-01-31 の形にしてください") from None
        return body

    @app.put("/api/memories/{memory_id}", dependencies=guard)
    def edit_memory(memory_id: int, body: MemoryIn):
        body, s = checked(body), session()
        vector = s.memory.embedder.encode_passages([body.content])[0]
        with s.memory.lock:
            new = s.store.edit_memory(memory_id, body.content, body.kind, body.importance, body.due_date, vector)
        if new is None:
            raise HTTPException(404, "その記憶はありません")
        return {"id": new}

    @app.post("/api/memories", dependencies=guard)
    def add_memory(body: MemoryIn):
        body, s = checked(body), session()
        vector = s.memory.embedder.encode_passages([body.content])[0]
        with s.memory.lock:
            new = s.store.add_memory(body.kind, body.content, detect_lang(body.content) or "ja", body.importance,
                                     body.due_date, (), vector)
        return {"id": new}

    @app.delete("/api/memories/{memory_id}", dependencies=guard)
    def delete_memory(memory_id: int):
        s = session()
        with s.memory.lock:
            if not s.store.delete_memory(memory_id):
                raise HTTPException(404, "その記憶はありません")
        return {}

    @app.post("/api/backup", dependencies=guard)
    def backup():
        target = runtime.data_dir / "backups" / f"companion-{datetime.now():%Y%m%d-%H%M%S}.db"
        session().store.backup(target)
        return {"path": str(target)}

    # ---- history -------------------------------------------------------------------------------------
    @app.delete("/api/history", dependencies=guard)
    def delete_history():
        s = session()
        runtime.abort_reply()
        with s.memory.lock:
            count = s.store.delete_history()
        hub.publish({"type": "reload"})
        return {"deleted": count}

    @app.post("/api/history/export", dependencies=guard)
    def export(format: str = "markdown"):
        """Write the history to a file in the data folder (works the same in a browser and in the app)."""
        messages = session().store.all_messages()          # the app's and Discord's
        if format == "json":
            body, suffix = json.dumps([vars(m) for m in messages], ensure_ascii=False, indent=2), "json"
        else:
            lines, day = ["# 会話履歴"], None
            for m in messages:
                if m.day != day:
                    day = m.day
                    lines.append(f"\n## {day}\n")
                who = "あなた" if m.role == "user" else "AI"
                if m.source != "app":
                    who += f"（{m.source.capitalize()}）"
                lines.append(f"- {m.created_at[11:16]} **{who}**: {m.content}")
            body, suffix = "\n".join(lines) + "\n", "md"
        target = runtime.data_dir / "exports" / f"history-{datetime.now():%Y%m%d-%H%M%S}.{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        return {"path": str(target), "messages": len(messages)}

    # ---- character -----------------------------------------------------------------------------------
    @app.get("/api/character", dependencies=guard)
    def character():
        return runtime.character.read()

    @app.put("/api/character", dependencies=guard)
    def save_character(body: CharacterIn):
        bad(lambda: runtime.character.save(body.name, body.user_address, body.system, body.examples))
        runtime.reload_character()
        return runtime.character.read()

    @app.delete("/api/character", dependencies=guard)
    def reset_character():
        runtime.character.reset()
        runtime.reload_character()
        return runtime.character.read()

    @app.get("/api/model", dependencies=guard)
    def model():
        path = runtime.character.model_path()
        if not path:
            raise HTTPException(404, "no model")
        return FileResponse(path, media_type="model/gltf-binary")

    @app.get("/api/portraits/{state}", dependencies=guard)
    def portrait(state: str):
        path = bad(lambda: runtime.character.portrait_path(state))
        if not path.is_file():
            raise HTTPException(404, "no image")
        return FileResponse(path, media_type="image/png")

    @app.put("/api/portraits/{state}", dependencies=guard)
    async def put_portrait(state: str, request: Request):
        data = await request.body()
        bad(lambda: runtime.character.save_portrait(state, data))
        hub.publish({"type": "portraits"})
        return {}

    @app.delete("/api/portraits/{state}", dependencies=guard)
    def delete_portrait(state: str):
        bad(lambda: runtime.character.delete_portrait(state))
        hub.publish({"type": "portraits"})
        return {}

    # ---- voices --------------------------------------------------------------------------------------
    @app.get("/api/voices", dependencies=guard)
    def voices():
        return {"voices": [v.public() for v in runtime.voices.list()],
                "current": runtime.settings.values(runtime.config)["voice"]}

    @app.get("/api/voices/audio", dependencies=guard)
    def voice_audio(id: str):
        return FileResponse(bad(lambda: runtime.voices.get(id)).wav, media_type="audio/wav")

    @app.post("/api/voices/design", dependencies=guard)
    def design(body: DesignIn):
        return {"folder": bad(lambda: runtime.design_voice(body.instruct, body.text, body.language, body.count))}

    @app.post("/api/voices", dependencies=guard)
    def save_voice(body: SaveVoiceIn):
        return bad(lambda: runtime.voices.save(body.id, body.name)).public()

    @app.delete("/api/voices", dependencies=guard)
    def delete_voice(id: str):
        if id == runtime.settings.values(runtime.config)["voice"]:
            raise HTTPException(400, "使用中の声は削除できません")
        bad(lambda: runtime.voices.delete(id))
        return {}

    @app.get("/api/readings", dependencies=guard)
    def readings():
        own = runtime.data_dir / "readings.yaml"
        path = own if own.is_file() else ROOT / (runtime.config.voice.readings or "config/readings.yaml")
        words = load_readings(path)
        return {lang: words.get(lang, {}) for lang in ("ja", "en", "zh")}

    @app.put("/api/readings", dependencies=guard)
    def save_readings(body: dict[str, dict[str, str]]):
        import yaml

        clean = {lang: {k.strip(): v.strip() for k, v in words.items() if k.strip() and v.strip()}
                 for lang, words in body.items() if lang in ("ja", "en", "zh")}
        runtime.data_dir.mkdir(parents=True, exist_ok=True)
        (runtime.data_dir / "readings.yaml").write_text(
            yaml.safe_dump(clean, allow_unicode=True, sort_keys=False), encoding="utf-8")
        runtime.reload_readings()
        return clean

    # ---- events --------------------------------------------------------------------------------------
    @app.websocket("/ws")
    async def events(ws: WebSocket):
        origin = ws.headers.get("origin")
        if ws.headers.get("host") not in hosts or (origin is not None and origin not in origins):
            await ws.close(code=4403)
            return
        await ws.accept()
        try:
            hello = json.loads(await asyncio.wait_for(ws.receive_text(), 10))
            if not hmac.compare_digest(str(hello.get("token", "")).encode(), token.encode()):
                raise ValueError
        except (ValueError, AttributeError, asyncio.TimeoutError):
            await ws.close(code=4401)
            return
        except WebSocketDisconnect:
            return
        with hub.subscribe() as q:
            await ws.send_json(runtime.status())

            async def send() -> None:
                while True:
                    await ws.send_json(await q.get())

            sender = asyncio.create_task(send())
            try:
                while True:
                    await ws.receive_text()          # requests use REST; this only notices the close
            except WebSocketDisconnect:
                pass
            finally:
                sender.cancel()
                with contextlib.suppress(BaseException):
                    await sender

    if frontend.is_dir():                            # the built screen, so a plain browser works too
        app.mount("/", StaticFiles(directory=frontend, html=True), name="screen")
    return app
