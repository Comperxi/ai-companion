import { useEffect, useState } from "react";
import { Status } from "../api";
import { Row, Toggle } from "./controls";
import { TabProps } from "./Settings";

const STATES: Record<Status["discord"]["state"], string> = {
  off: "使っていません",
  no_owner: "自分のユーザーIDを入力してください",
  no_token: "環境変数 DISCORD_BOT_TOKEN がありません。設定してからアプリを起動し直してください",
  no_library: "discord.py が入っていません（docs/discord.md の手順で追加します）",
  connecting: "接続しています…",
  ready: "接続しました",
  error: "接続できません",
};

/** A Discord ID, saved when the field is left or Enter is pressed. Empty means none. */
function IdField({ label, value, onSave }: { label: string; value: string | null; onSave: (v: string | null) => void }) {
  const [shown, setShown] = useState(value ?? "");
  useEffect(() => setShown(value ?? ""), [value]);
  const save = () => {
    const next = shown.trim();
    if (next !== (value ?? "")) onSave(next || null);
  };
  return (
    <input inputMode="numeric" aria-label={label} value={shown} placeholder="17〜20桁の数字"
      onChange={(e) => setShown(e.target.value)} onBlur={save}
      onKeyDown={(e) => e.key === "Enter" && save()} />
  );
}

export function DiscordTab({ companion, data, change }: TabProps) {
  const v = data.values;
  const { state, detail } = companion.status.discord;
  return (
    <>
      <p>
        Discord で文字の会話をします。返事をするのは自分だけで、ほかの人の発言は無視し、送信もしません。
        長期記憶はこのアプリと共通で、直近の会話の流れは別です。アプリを開いている間だけ動きます。
      </p>
      <Row label="Discord を使う">
        <Toggle label="Discord を使う" value={v.discord_on} onChange={(discord_on) => change({ discord_on })} />
      </Row>
      <Row label="自分のユーザーID" help="この人の発言にだけ返事をします">
        <IdField label="自分のユーザーID" value={v.discord_owner_id}
          onSave={(discord_owner_id) => change({ discord_owner_id })} />
      </Row>
      <Row label="チャンネルID" help="DM のほかに返事をするサーバーのチャンネル（1つ）。空なら DM だけです">
        <IdField label="チャンネルID" value={v.discord_channel_id}
          onSave={(discord_channel_id) => change({ discord_channel_id })} />
      </Row>
      <Row label="状態">
        <span role="status">
          {STATES[state]}
          {detail && `（${detail}）`}
        </span>
      </Row>
    </>
  );
}
