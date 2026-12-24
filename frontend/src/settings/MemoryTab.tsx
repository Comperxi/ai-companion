import { useEffect, useState } from "react";
import { Confirm, Row, Toggle } from "./controls";
import { TabProps } from "./Settings";

type Memory = {
  id: number;
  kind: string;
  content: string;
  importance: number;
  due_date: string | null;
  updated_at: string;
};
type Draft = { id: number | null; kind: string; content: string; importance: number; due_date: string };

const KIND: Record<string, string> = {
  profile: "プロフィール",
  preference: "好み",
  event: "出来事",
  plan: "予定・約束",
  relationship: "関係性",
  diary: "日記",
};

export function MemoryTab({ companion, data, change }: TabProps) {
  const { api, fail, versions } = companion;
  const [memories, setMemories] = useState<Memory[]>([]);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [reload, setReload] = useState(0);
  const [note, setNote] = useState("");

  useEffect(() => {
    api.get<{ memories: Memory[] }>(`/api/memories?q=${encodeURIComponent(query)}`)
      .then((r) => setMemories([...r.memories].reverse()))
      .catch(fail);
  }, [api, fail, query, reload, versions.memory]);

  const save = () => {
    const d = draft!;
    const body = { kind: d.kind, content: d.content, importance: d.importance, due_date: d.due_date || null };
    (d.id === null ? api.post("/api/memories", body) : api.put(`/api/memories/${d.id}`, body))
      .then(() => {
        setDraft(null);
        setReload((n) => n + 1);
      })
      .catch(fail);
  };

  const editor = draft && (
    <div className="editor">
      <textarea rows={2} aria-label="内容" value={draft.content}
        onChange={(e) => setDraft({ ...draft, content: e.target.value })} />
      <div className="buttons">
        <select aria-label="種類" value={draft.kind} onChange={(e) => setDraft({ ...draft, kind: e.target.value })}>
          {Object.entries(KIND).map(([k, label]) => (
            <option key={k} value={k}>{label}</option>
          ))}
        </select>
        <label>
          重要度
          <select value={draft.importance}
            onChange={(e) => setDraft({ ...draft, importance: Number(e.target.value) })}>
            {[1, 2, 3, 4, 5].map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <label>
          期日
          <input type="date" value={draft.due_date} onChange={(e) => setDraft({ ...draft, due_date: e.target.value })} />
        </label>
        <button className="primary" disabled={!draft.content.trim()} onClick={save}>保存</button>
        <button onClick={() => setDraft(null)}>やめる</button>
      </div>
    </div>
  );

  return (
    <>
      <Row label="自動で覚える" help="会話が途切れたときに、覚えることを抜き出します">
        <Toggle label="自動で覚える" value={data.values.auto_memory}
          onChange={(auto_memory) => change({ auto_memory })} />
      </Row>
      <div className="buttons">
        <input type="search" placeholder="記憶を検索" aria-label="記憶を検索" value={query}
          onChange={(e) => setQuery(e.target.value)} />
        <button onClick={() => setDraft({ id: null, kind: "profile", content: "", importance: 3, due_date: "" })}>
          追加
        </button>
        <button onClick={() => api.post<{ path: string }>("/api/backup")
          .then((r) => setNote(`保存しました: ${r.path}`)).catch(fail)}>
          バックアップ
        </button>
        <span>{note}</span>
      </div>
      <p className="hint">記憶と会話は毎日自動でバックアップします（データフォルダの backups、7日分）。</p>
      {draft?.id === null && editor}
      {!memories.length && <p className="hint">{query ? "該当する記憶はありません。" : "覚えていることはまだありません。"}</p>}
      <ul className="memories">
        {memories.map((m) =>
          draft?.id === m.id ? (
            <li key={m.id}>{editor}</li>
          ) : (
            <li key={m.id}>
              <div>
                <p>{m.content}</p>
                <small>
                  {KIND[m.kind] ?? m.kind}・重要度 {m.importance}
                  {m.due_date ? `・${m.due_date}` : ""}・{m.updated_at.slice(0, 10)}
                </small>
              </div>
              <button onClick={() => setDraft({ id: m.id, kind: m.kind, content: m.content,
                importance: m.importance, due_date: m.due_date ?? "" })}>
                編集
              </button>
              <Confirm label="削除" confirm="削除しますか？"
                onConfirm={() => api.del(`/api/memories/${m.id}`).then(() => setReload((n) => n + 1)).catch(fail)} />
            </li>
          ),
        )}
      </ul>
    </>
  );
}
