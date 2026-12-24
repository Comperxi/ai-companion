import { Row, Slider, Toggle } from "./controls";
import { TabProps } from "./Settings";

export function InputTab({ companion, data, change }: TabProps) {
  const v = data.values;
  const device = (kind: "input" | "output", key: "input_device" | "output_device") => (
    <select aria-label={kind === "input" ? "マイク" : "スピーカー"} value={v[key] ?? ""}
      onChange={(e) => change({ [key]: e.target.value === "" ? null : Number(e.target.value) })}>
      <option value="">Windowsの既定に従う</option>
      {data.devices[kind].map((d) => (
        <option key={d.id} value={d.id}>{d.name}</option>
      ))}
    </select>
  );
  return (
    <>
      <Row label="マイクを使う">
        <Toggle label="マイクを使う" value={v.mic_on} onChange={(mic_on) => change({ mic_on })} />
      </Row>
      <Row label="入力レベル" help="話して動くことを確かめます">
        <div className="meter">
          <div style={{ width: `${Math.round(companion.level * 100)}%` }} />
        </div>
      </Row>
      <Row label="マイク">{device("input", "input_device")}</Row>
      <Row label="スピーカー">{device("output", "output_device")}</Row>
      <Row label="声とみなす強さ" help="雑音に反応するときは上げ、拾わないときは下げます">
        <Slider label="声とみなす強さ" min={0.1} max={0.95} step={0.05} value={v.vad_threshold}
          onChange={(vad_threshold) => change({ vad_threshold })} />
      </Row>
      <Row label="話し終わりとみなす無音" help="短いと速く返り、息継ぎで切れやすくなります">
        <Slider label="話し終わりとみなす無音" min={150} max={1500} step={50} unit=" ms" value={v.vad_silence_ms}
          onChange={(vad_silence_ms) => change({ vad_silence_ms })} />
      </Row>
      <Row label="割り込み" help="返答の再生中に話すと止まります。実際の部屋では未確認です">
        <Toggle label="割り込み" value={v.barge_in} onChange={(barge_in) => change({ barge_in })} />
      </Row>
      <Row label="エコー除去" help="割り込みのときに、スピーカーの音をマイクから除きます。ヘッドホンなら不要です">
        <Toggle label="エコー除去" value={v.echo_cancel} onChange={(echo_cancel) => change({ echo_cancel })} />
      </Row>
      <Row label="返答の先行準備" help="話の間が空いた時点で返答を作り始めます。速くなる代わりにAPIの呼び出しが約3割増えます">
        <Toggle label="返答の先行準備" value={v.speculate_llm}
          onChange={(speculate_llm) => change({ speculate_llm })} />
      </Row>
      <Row label="相づち" help="返答が遅いときに「ん。」などを再生するまでの時間。0で使いません">
        <Slider label="相づちまでの時間" min={0} max={2000} step={100} unit=" ms" value={v.filler_after_ms}
          onChange={(filler_after_ms) => change({ filler_after_ms })} />
      </Row>
    </>
  );
}
