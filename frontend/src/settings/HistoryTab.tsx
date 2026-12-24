import { useState } from "react";
import { Confirm, Row } from "./controls";
import { TabProps } from "./Settings";

export function HistoryTab({ companion, data, change }: TabProps) {
  const { api, fail } = companion;
  const [note, setNote] = useState("");

  const write = (format: "markdown" | "json") =>
    api.post<{ path: string; messages: number }>(`/api/history/export?format=${format}`)
      .then((r) => setNote(`${r.messages} 件を書き出しました: ${r.path}`))
      .catch(fail);

  return (
    <>
      <Row label="保存期間" help="これより古い会話は削除します。覚えたこと（記憶）は残ります">
        <select aria-label="保存期間" value={data.values.retention_days}
          onChange={(e) => change({ retention_days: Number(e.target.value) })}>
          <option value={0}>無期限</option>
          <option value={30}>30日</option>
          <option value={90}>90日</option>
          <option value={365}>1年</option>
        </select>
      </Row>
      <Row label="書き出し">
        <button onClick={() => write("markdown")}>Markdown</button>
        <button onClick={() => write("json")}>JSON</button>
        <span>{note}</span>
      </Row>
      <Row label="すべて削除"
        help="会話・要約・日記を削除します。元に戻せません。ほかの記憶は「記憶」で削除します。自動バックアップ（データフォルダの backups、7日分）には残ります">
        <Confirm label="履歴を削除" confirm="会話の履歴をすべて削除しますか？"
          onConfirm={() => api.del<{ deleted: number }>("/api/history")
            .then((r) => setNote(`${r.deleted} 件を削除しました`)).catch(fail)} />
      </Row>
    </>
  );
}
