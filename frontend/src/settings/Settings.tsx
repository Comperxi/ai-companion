import { useEffect, useRef, useState } from "react";
import { Companion } from "../useCompanion";
import { SettingsData, useSettings } from "../useSettings";
import { CharacterTab } from "./CharacterTab";
import { DiscordTab } from "./DiscordTab";
import { HistoryTab } from "./HistoryTab";
import { InputTab } from "./InputTab";
import { LanguageTab } from "./LanguageTab";
import { MemoryTab } from "./MemoryTab";
import { ModelTab } from "./ModelTab";
import { VoiceTab } from "./VoiceTab";

export type TabProps = {
  companion: Companion;
  data: SettingsData;
  change: ReturnType<typeof useSettings>["change"];
};

const TABS = [
  ["character", "キャラクター", CharacterTab],
  ["voice", "声", VoiceTab],
  ["language", "言語", LanguageTab],
  ["input", "音声入力", InputTab],
  ["memory", "記憶", MemoryTab],
  ["model", "モデル", ModelTab],
  ["discord", "Discord", DiscordTab],
  ["history", "履歴", HistoryTab],
] as const;

export function Settings({ companion, settings, onClose }: {
  companion: Companion;
  settings: ReturnType<typeof useSettings>;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<(typeof TABS)[number][0]>("character");
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
  }, []);
  const Body = TABS.find((t) => t[0] === tab)![2];
  return (
    <dialog ref={dialog} className="settings" onClose={onClose} aria-label="設定">
      <nav role="tablist">
        {TABS.map(([id, label]) => (
          <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""}
            onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
        <span className="spacer" />
        <button onClick={onClose}>閉じる</button>
      </nav>
      <div className="panel" role="tabpanel">
        {companion.problem && (
          <div className="banner" role="alert">
            {companion.problem} <button onClick={() => companion.setProblem(null)}>×</button>
          </div>
        )}
        {settings.data ? (
          <Body companion={companion} data={settings.data} change={settings.change} />
        ) : (
          <p>読み込んでいます…</p>
        )}
      </div>
    </dialog>
  );
}
