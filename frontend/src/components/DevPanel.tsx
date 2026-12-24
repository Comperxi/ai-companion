import { Companion } from "../useCompanion";

const COLUMNS: [string, string][] = [
  ["detected_ms", "無音"],
  ["asr_done_ms", "認識"],
  ["first_phrase_ms", "最初の句"],
  ["first_audio_ms", "最初の音"],
];

export function DevPanel({ companion }: { companion: Companion }) {
  const { vram, timings } = companion;
  return (
    <div className="dev">
      <p>VRAM: {vram ? `${vram.used_mb} / ${vram.total_mb} MB` : "取得できません"}</p>
      <table>
        <caption>直近の返答（ms。声は発話終了から、入力は送信から）</caption>
        <thead>
          <tr>
            {COLUMNS.map(([k, label]) => (
              <th key={k}>{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {timings.slice(0, 5).map((t, i) => (
            <tr key={i}>
              {COLUMNS.map(([k]) => (
                <td key={k}>{k in t ? Math.round(t[k]) : "–"}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
