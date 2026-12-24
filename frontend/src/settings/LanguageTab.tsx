import { Row } from "./controls";
import { TabProps } from "./Settings";

export function LanguageTab({ data, change }: TabProps) {
  return (
    <>
      <Row label="返答の言語" help="自動は、話した（入力した）言語で返します">
        <select aria-label="返答の言語" value={data.values.reply_language}
          onChange={(e) => change({ reply_language: e.target.value as "auto" | "ja" | "en" | "zh" })}>
          <option value="auto">自動</option>
          <option value="ja">日本語に固定</option>
          <option value="en">英語に固定</option>
          <option value="zh">中国語に固定</option>
        </select>
      </Row>
      <p className="hint">画面の言語は日本語のみです。</p>
    </>
  );
}
