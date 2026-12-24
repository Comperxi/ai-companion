import { Row, Slider } from "./controls";
import { TabProps } from "./Settings";

export function ModelTab({ data, change }: TabProps) {
  const { values: v, models } = data;
  return (
    <>
      <Row label="フロント（会話・記憶）" help="ローカルモデルは自動起動します。クラウドを選ぶと会話と記憶が送信されます。">
        <select aria-label="会話のモデル" value={v.llm} onChange={(e) => change({ llm: e.target.value })}>
          {models.llm.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}（{m.backend === "openai" ? "クラウド" : "ローカル"}）
            </option>
          ))}
        </select>
      </Row>
      <Row label="バック（長い依頼）" help="クラウドへの委任時は会話履歴と関連する記憶を送信します。処理中は切り替えできません。">
        <select aria-label="委任先" value={v.back_llm} onChange={(e) => change({ back_llm: e.target.value })}>
          <option value="off">委任しない</option>
          {models.llm.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}（{m.backend === "openai" ? "クラウド" : "ローカル"}）
            </option>
          ))}
        </select>
      </Row>
      <Row label="読み上げのモデル（TTS）" help="変えると読み上げの準備をやり直します">
        <select aria-label="読み上げのモデル" value={v.tts_variant}
          onChange={(e) => change({ tts_variant: e.target.value })}>
          {models.tts_variants.map((t) => (
            <option key={t.name} value={t.name}>{t.name}</option>
          ))}
        </select>
      </Row>
      <Row label="音声認識の実行先"
        help="SenseVoice は日本語を必要に応じて再認識します。変えると数秒間、聞き取りが止まります">
        <select aria-label="音声認識の実行先" value={v.asr_device}
          onChange={(e) => change({ asr_device: e.target.value as "sense" | "gpu" | "cpu" })}>
          <option value="sense">SenseVoice + ReazonSpeech（CPU・標準）</option>
          <option value="gpu">Whisper（GPU）</option>
          <option value="cpu">Whisper（CPU）</option>
        </select>
      </Row>
      <Row label="会話に渡す履歴の上限" help="トークンの概算">
        <Slider label="履歴の上限" min={800} max={8000} step={200} value={v.history_max_tokens}
          onChange={(history_max_tokens) => change({ history_max_tokens })} />
      </Row>
      <Row label="要約を始める量" help="要約していない履歴がこれを超えたら、古い部分を要約します">
        <Slider label="要約を始める量" min={600} max={6000} step={200} value={v.summarize_over_tokens}
          onChange={(summarize_over_tokens) => change({ summarize_over_tokens })} />
      </Row>
      <h3>固定の構成</h3>
      <dl>
        <dt>音声認識</dt>
        <dd>{models.asr.model}（{models.asr.engine ?? "qwen"}）</dd>
        <dt>記憶の検索</dt>
        <dd>{models.embedding}（CPU）</dd>
        <dt>データの場所</dt>
        <dd>{data.data_dir}</dd>
      </dl>
      <p className="hint">会話モデルは config/llm.yaml、音声ワーカーは config/phase0.yaml で設定します。</p>
    </>
  );
}
