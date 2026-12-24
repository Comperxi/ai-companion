import { useEffect, useRef, useState } from "react";
import { Confirm, Row, Slider } from "./controls";
import { TabProps } from "./Settings";

type Voice = { id: string; name: string; group: string; text: string };
const LANGS = ["ja", "en", "zh"] as const;
const LANG_LABEL = { ja: "日本語", en: "英語", zh: "中国語" };
type Words = Record<(typeof LANGS)[number], Record<string, string>>;

const GROUPS: [string, string][] = [
  ["candidate", "作った候補（聞いて、気に入ったら名前を付けて保存）"],
  ["user", "保存した声"],
  ["default", "既定"],
  ["saved", "同梱の声"],
];

const toLines = (words: Record<string, string>) =>
  Object.entries(words).map(([k, v]) => `${k} = ${v}`).join("\n");
const fromLines = (text: string) =>
  Object.fromEntries(
    text.split("\n").map((l) => l.split("=")).filter((p) => p.length === 2)
      .map(([k, v]) => [k.trim(), v.trim()]).filter(([k, v]) => k && v),
  );

export function VoiceTab({ companion, data, change }: TabProps) {
  const { api, fail, versions, status } = companion;
  const [voices, setVoices] = useState<Voice[]>([]);
  const [names, setNames] = useState<Record<string, string>>({});
  const [reload, setReload] = useState(0);
  const [design, setDesign] = useState({ instruct: "", text: "ん、おはよ。今日は静かだね。雨の音を聞きながら、少しぼんやりしてた。",
    language: "Japanese", count: 3 });
  const [words, setWords] = useState<Record<(typeof LANGS)[number], string> | null>(null);
  const [note, setNote] = useState("");
  const player = useRef<HTMLAudioElement>(null);
  const url = useRef<string | null>(null);
  const v = data.values;

  useEffect(() => {
    api.get<{ voices: Voice[] }>("/api/voices").then((r) => setVoices(r.voices)).catch(fail);
  }, [api, fail, versions.voices, reload]);
  useEffect(() => {
    api.get<Words>("/api/readings")
      .then((w) => setWords({ ja: toLines(w.ja), en: toLines(w.en), zh: toLines(w.zh) }))
      .catch(fail);
  }, [api, fail]);
  useEffect(() => () => void (url.current && URL.revokeObjectURL(url.current)), []);

  const play = async (id: string) => {
    try {
      if (url.current) URL.revokeObjectURL(url.current);
      url.current = await api.blobUrl(`/api/voices/audio?id=${encodeURIComponent(id)}`);
      if (player.current) {
        player.current.src = url.current;
        await player.current.play();
      }
    } catch (e) {
      fail(e);
    }
  };
  const busy = status.voice === "loading" || status.voice === "designing";

  return (
    <>
      <Row label="話す速さ" help="高さは変えません">
        <Slider label="話す速さ" min={0.7} max={1.4} step={0.05} unit=" 倍" value={v.speed}
          onChange={(speed) => change({ speed })} />
      </Row>
      <Row label="音量">
        <Slider label="音量" min={0} max={1.5} step={0.05} value={v.volume} onChange={(volume) => change({ volume })} />
      </Row>

      <h3>声を選ぶ</h3>
      <p className="hint">変えると読み上げの準備をやり直します（1分ほど）。</p>
      <audio ref={player} controls />
      {GROUPS.map(([group, title]) => {
        const list = voices.filter((x) => x.group === group);
        if (!list.length) return null;
        return (
          <div key={group}>
            <h4>{title}</h4>
            {list.map((voice) => (
              <div className="voice" key={voice.id}>
                <button onClick={() => play(voice.id)} aria-label={`${voice.name}を聞く`}>▶</button>
                <span title={voice.text}>{voice.name}</span>
                {group === "candidate" && (
                  <>
                    <input placeholder="名前" aria-label={`${voice.name}の保存名`} value={names[voice.id] ?? ""}
                      onChange={(e) => setNames({ ...names, [voice.id]: e.target.value })} />
                    <button disabled={!names[voice.id]?.trim()}
                      onClick={() => api.post("/api/voices", { id: voice.id, name: names[voice.id] })
                        .then(() => setReload((n) => n + 1)).catch(fail)}>
                      保存
                    </button>
                  </>
                )}
                {group !== "candidate" &&
                  (v.voice === voice.id ? (
                    <strong>使用中</strong>
                  ) : (
                    <button disabled={busy} onClick={() => change({ voice: voice.id })}>この声にする</button>
                  ))}
                {(group === "user" || group === "candidate") && v.voice !== voice.id && (
                  <Confirm label="削除" confirm="削除しますか？"
                    onConfirm={() => api.del(`/api/voices?id=${encodeURIComponent(voice.id)}`)
                      .then(() => setReload((n) => n + 1)).catch(fail)} />
                )}
              </div>
            ))}
          </div>
        );
      })}

      <h3>声を作る（VoiceDesign）</h3>
      <p className="hint">声の特徴を文章で指定して候補を作ります。作成中（数分）は読み上げが止まります。初回はモデルの読み込みに時間がかかります。</p>
      <label className="block">
        <span>声の説明（英語が安定します）</span>
        <textarea rows={3} value={design.instruct}
          placeholder="A calm, low-energy young woman. Slightly low pitch, soft and a little husky."
          onChange={(e) => setDesign({ ...design, instruct: e.target.value })} />
      </label>
      <label className="block">
        <span>読み上げる文（この声の見本になります）</span>
        <textarea rows={2} value={design.text} onChange={(e) => setDesign({ ...design, text: e.target.value })} />
      </label>
      <div className="buttons">
        <select value={design.language} aria-label="文の言語"
          onChange={(e) => setDesign({ ...design, language: e.target.value })}>
          <option value="Japanese">日本語</option>
          <option value="English">英語</option>
          <option value="Chinese">中国語</option>
        </select>
        <select value={design.count} aria-label="候補の数"
          onChange={(e) => setDesign({ ...design, count: Number(e.target.value) })}>
          {[1, 2, 3, 4, 5].map((n) => (
            <option key={n} value={n}>{n}個</option>
          ))}
        </select>
        <button className="primary" disabled={busy || !design.instruct.trim() || !design.text.trim()}
          onClick={() => api.post("/api/voices/design", design).catch(fail)}>
          候補を作る
        </button>
        <span>{status.voice === "designing" ? "作成しています…" : ""}</span>
      </div>

      <h3>読み辞書</h3>
      <p className="hint">読み間違える語を「表記 = 読み」の形で1行ずつ書きます。画面の表示は変わりません。</p>
      {words &&
        LANGS.map((l) => (
          <label className="block" key={l}>
            <span>{LANG_LABEL[l]}</span>
            <textarea rows={3} value={words[l]}
              onChange={(e) => { setNote(""); setWords({ ...words, [l]: e.target.value }); }} />
          </label>
        ))}
      <div className="buttons">
        <button disabled={!words}
          onClick={() => api.put("/api/readings",
            { ja: fromLines(words!.ja), en: fromLines(words!.en), zh: fromLines(words!.zh) })
            .then(() => setNote("保存しました")).catch(fail)}>
          辞書を保存
        </button>
        <span>{note}</span>
      </div>
    </>
  );
}
