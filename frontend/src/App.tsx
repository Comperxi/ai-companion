import { useEffect, useMemo, useState } from "react";
import { Api, Conn, findBackend } from "./api";
import { Character } from "./components/Character";
import { Chat } from "./components/Chat";
import { DevPanel } from "./components/DevPanel";
import { Settings } from "./settings/Settings";
import { useCompanion } from "./useCompanion";
import { useSettings } from "./useSettings";

export function App() {
  const [conn, setConn] = useState<Conn | null | undefined>(undefined);

  useEffect(() => {
    let timer: number | undefined;
    let gone = false;
    const look = async () => {
      const found = await findBackend();
      if (gone) return;
      setConn(found);
      if (!found && "__TAURI_INTERNALS__" in window) timer = window.setTimeout(look, 1000);
    };
    look();
    window.addEventListener("hashchange", look); // the address with the token pasted into an open page
    return () => {
      window.removeEventListener("hashchange", look);
      gone = true;
      window.clearTimeout(timer);
    };
  }, []);

  if (conn === undefined) return <div className="notice">接続しています…</div>;
  if (!conn)
    return (
      <div className="notice">
        <p>本体が見つかりません。</p>
        <p>
          <code>scripts\start.ps1</code> で起動するか、起動時に表示されるアドレスを開いてください。
        </p>
      </div>
    );
  return <Screen conn={conn} />;
}

const IN_APP = "__TAURI_INTERNALS__" in window;

async function quitApp() {
  const { invoke } = await import("@tauri-apps/api/core");
  await invoke("quit_app");
}

const STATE_LABEL ={ idle: "待機", listening: "聞き取り中", thinking: "考え中", speaking: "話し中" };

function Screen({ conn }: { conn: Conn }) {
  const api = useMemo(() => new Api(conn), [conn]);
  const companion = useCompanion(api);
  const settings = useSettings(companion);
  const [open, setOpen] = useState(false);
  const [dev, setDev] = useState(false);
  const { status, linked, problem } = companion;
  const values = settings.data?.values;
  const micOn = values?.mic_on;
  const change = settings.change;

  useEffect(() => {
    if (!IN_APP || micOn === undefined) return;
    let stop: (() => void) | undefined;
    let gone = false;
    import("@tauri-apps/api/event").then(async ({ listen }) => {
      const unlisten = await listen("toggle-mic", () => change({ mic_on: !micOn }));
      if (gone) unlisten();
      else stop = unlisten;
    });
    return () => {
      gone = true;
      stop?.();
    };
  }, [micOn, change]);

  const voice =
    status.voice === "loading"
      ? "音声を準備しています…"
      : status.voice === "designing"
        ? "声を作成しています…"
        : status.voice === "error"
          ? "音声を使えません"
          : status.voice === "off"
            ? "テキストのみ"
            : null;

  return (
    <div className="app">
      <header>
        <span className={`state ${linked ? status.state : "offline"}`} role="status">
          {linked ? STATE_LABEL[status.state] : "本体と接続が切れています"}
        </span>
        {voice && (
          <span className="voice-state" title={status.voice_error ?? undefined}>
            {voice}
          </span>
        )}
        {status.voice === "error" && (
          <button onClick={() => api.post("/api/voice/restart").catch(companion.fail)}>音声を読み込み直す</button>
        )}
        <span className="spacer" />
        <button className={dev ? "on" : ""} onClick={() => setDev(!dev)} aria-pressed={dev}>
          開発者表示
        </button>
        <button onClick={() => setOpen(true)}>設定</button>
        {IN_APP && (
          <button title="窓の × と同じです。音声の処理も終了します" onClick={quitApp}>
            終了
          </button>
        )}
      </header>
      {status.delegation && <div className="banner" role="status">{status.delegation}</div>}
      {status.error && <div className="banner">会話を始められません: {status.error}</div>}
      {status.mic_error && <div className="banner">{status.mic_error}</div>}
      <main>
        <aside>
          <Character companion={companion} values={values} />
          <div className="mic">
            <button
              className={status.mic ? "on" : ""}
              disabled={!values || !status.mic_allowed}
              onClick={() => settings.change({ mic_on: !values!.mic_on })}
              aria-pressed={values?.mic_on ?? false}
            >
              {values?.mic_on ? "マイク ON" : "マイク OFF"}
            </button>
            <div className="meter" aria-label="入力レベル">
              <div style={{ width: `${Math.round(companion.level * 100)}%` }} />
            </div>
            <small>
              {!status.mic_allowed
                ? "マイクを使わない設定で起動しています"
                : values?.mic_on && !status.mic && status.voice !== "ready"
                  ? "音声の準備ができると聞き取りを始めます"
                  : values?.barge_in
                    ? "話しかけると返答を止めます"
                    : "返答の再生中は聞き取りません"}
            </small>
          </div>
          {dev && <DevPanel companion={companion} />}
        </aside>
        <Chat companion={companion} readAloud={values?.read_aloud ?? true}
          onReadAloud={(v) => settings.change({ read_aloud: v })} />
      </main>
      {problem && (
        <div className="toast" role="alert">
          <span>{problem}</span>
          <button onClick={() => companion.setProblem(null)}>閉じる</button>
        </div>
      )}
      {open && <Settings companion={companion} settings={settings} onClose={() => setOpen(false)} />}
    </div>
  );
}
