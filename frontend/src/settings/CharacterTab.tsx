import { useEffect, useRef, useState } from "react";
import { PORTRAIT_STATES } from "../components/Character";
import { Confirm, Row, Slider, Toggle } from "./controls";
import { TabProps } from "./Settings";

type Info = {
  id: string;
  credits: string[];
  custom: boolean;
  name: string;
  user_address: string;
  system: string;
  examples: Record<string, string>;
  portraits: string[];
  model: boolean;
};

const LANG_LABEL: Record<string, string> = { ja: "日本語", en: "英語", zh: "中国語" };

const PORTRAIT_LABEL: Record<string, string> = {
  idle: "待機",
  listening: "聞き取り中",
  thinking: "考え中",
  speaking: "話し中",
  speaking_open: "話し中（口を開く）",
};

export function CharacterTab({ companion, data, change }: TabProps) {
  const { api, fail, versions } = companion;
  const [saved, setSaved] = useState<Info | null>(null);
  const [draft, setDraft] = useState<Info | null>(null);
  const [lang, setLang] = useState("ja");
  const [done, setDone] = useState("");

  const show = (info: Info) => {
    setSaved(info);
    setDraft(info);
  };
  const changed = !!draft && !!saved &&
    JSON.stringify({ ...draft, portraits: 0 }) !== JSON.stringify({ ...saved, portraits: 0 });
  const dirty = useRef(changed);
  dirty.current = changed;
  // read again when another character was chosen, without throwing away what is being typed
  useEffect(() => {
    let gone = false;
    api.get<Info>("/api/character")
      .then((i) => !gone && !dirty.current && show(i))
      .catch(fail);
    return () => {
      gone = true;
    };
  }, [api, fail, versions.all, data]);
  useEffect(() => {
    // pictures change without discarding what is being typed
    api.get<Info>("/api/character")
      .then((i) => setDraft((d) => (d ? { ...d, portraits: i.portraits } : i)))
      .catch(fail);
  }, [api, fail, versions.portraits]);

  // never show (or save) one character's text while another one is chosen
  if (!draft || !saved || draft.id !== data.values.character) return <p>読み込んでいます…</p>;
  const edit = (patch: Partial<Info>) => {
    setDone("");
    setDraft({ ...draft, ...patch });
  };
  const save = () =>
    api
      .put<Info>("/api/character", {
        name: draft.name,
        user_address: draft.user_address,
        system: draft.system,
        examples: draft.examples,
      })
      .then((i) => {
        show(i);
        setDone("保存しました。次の返答から反映されます。");
      })
      .catch(fail);

  return (
    <>
      <Row label="キャラクター" help={changed ? "切り替える前に、編集を保存するか取り消してください"
        : "声もそのキャラクターのものになります。会話の履歴と記憶は共通です"}>
        <select aria-label="キャラクター" value={data.values.character} disabled={changed}
          onChange={(e) => { setDone(""); change({ character: e.target.value }); }}>
          {data.characters.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name || (c.id === "default" ? "最初のキャラクター（名前なし）" : c.id)}
            </option>
          ))}
        </select>
      </Row>
      <p className="hint">
        {draft.custom
          ? "編集したキャラクター（データフォルダに保存）を使っています。"
          : "同梱のキャラクターを使っています。保存すると、データフォルダに写しを作ります。"}
      </p>
      <Row label="名前" help="空欄なら名乗りません">
        <input value={draft.name} maxLength={40} aria-label="名前" onChange={(e) => edit({ name: e.target.value })} />
      </Row>
      <Row label="ユーザーの呼び方" help="空欄なら指定しません">
        <input value={draft.user_address} maxLength={40} aria-label="ユーザーの呼び方"
          onChange={(e) => edit({ user_address: e.target.value })} />
      </Row>
      <label className="block">
        <span>性格・口調・一人称・背景（キャラクターへの指示。英語で書かれています）</span>
        <textarea rows={14} value={draft.system} onChange={(e) => edit({ system: e.target.value })} />
      </label>
      <label className="block">
        <span>
          会話例（YAML）
          <select value={lang} aria-label="会話例の言語" onChange={(e) => setLang(e.target.value)}>
            {Object.keys(draft.examples).map((k) => (
              <option key={k} value={k}>
                {LANG_LABEL[k] ?? k}
              </option>
            ))}
          </select>
        </span>
        <textarea rows={12} className="code" spellCheck={false} value={draft.examples[lang] ?? ""}
          onChange={(e) => edit({ examples: { ...draft.examples, [lang]: e.target.value } })} />
      </label>
      <div className="buttons">
        <button className="primary" disabled={!changed} onClick={save}>
          保存
        </button>
        <button disabled={!changed} onClick={() => setDraft({ ...saved, portraits: draft.portraits })}>
          変更を取り消す
        </button>
        {draft.custom && (
          <Confirm label="同梱の内容に戻す" confirm="編集した内容を削除しますか？"
            onConfirm={() => api.del<Info>("/api/character").then(show).catch(fail)} />
        )}
        <span>{done}</span>
      </div>
      {draft.credits.length > 0 && (
        <>
          <h3>クレジット</h3>
          <ul className="hint">
            {draft.credits.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </>
      )}
      {draft.model && (
        <>
          <h3>3D表示</h3>
          <p className="hint">頭の上でカーソルを左右に動かすと、なでられます。</p>
          <Row label="3Dで表示する" help="オフにすると、立ち絵か仮の絵にします（GPUを使いません）">
            <Toggle label="3Dで表示する" value={data.values.model_3d} onChange={(model_3d) => change({ model_3d })} />
          </Row>
          <Row label="描画の細かさ" help="大きいほど鮮明で、GPUを使います">
            <Slider label="描画の細かさ" min={0.5} max={2} step={0.25} unit=" 倍" value={data.values.model_scale}
              onChange={(model_scale) => change({ model_scale })} />
          </Row>
          <Row label="画像の大きさの上限" help="小さいほどGPUのメモリを使いません。モデルのファイルは変えません">
            <select aria-label="画像の大きさの上限" value={data.values.model_texture}
              onChange={(e) => change({ model_texture: Number(e.target.value) })}>
              {[512, 1024, 2048, 4096].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </Row>
        </>
      )}
      <h3>立ち絵</h3>
      <p className="hint">PNG画像を状態ごとに指定します。ない状態は「待機」の絵、全部なければ仮の絵を表示します。</p>
      {PORTRAIT_STATES.map((state) => (
        <Row key={state} label={PORTRAIT_LABEL[state]} help={draft.portraits.includes(state) ? "設定済み" : "なし"}>
          <input type="file" accept="image/png" aria-label={`${PORTRAIT_LABEL[state]}の画像`}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) api.upload(`/api/portraits/${state}`, file).catch(fail);
              e.target.value = "";
            }} />
          {draft.portraits.includes(state) && (
            <button onClick={() => api.del(`/api/portraits/${state}`).catch(fail)}>外す</button>
          )}
        </Row>
      ))}
    </>
  );
}
