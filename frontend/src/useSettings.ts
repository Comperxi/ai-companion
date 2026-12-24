import { useCallback, useEffect, useState } from "react";
import { Companion } from "./useCompanion";

export type Values = {
  mic_on: boolean;
  read_aloud: boolean;
  volume: number;
  speed: number;
  reply_language: "auto" | "ja" | "en" | "zh";
  character: string;
  model_3d: boolean;
  model_scale: number;
  model_texture: number;
  auto_memory: boolean;
  retention_days: number;
  vad_threshold: number;
  vad_silence_ms: number;
  barge_in: boolean;
  echo_cancel: boolean;
  speculate_llm: boolean;
  filler_after_ms: number;
  input_device: number | null;
  output_device: number | null;
  extract_idle_s: number;
  tts_variant: string;
  voice: string;
  asr_device: "sense" | "gpu" | "cpu";
  llm: string;
  back_llm: string;
  music_on: boolean;
  music_launch: boolean;
  discord_on: boolean;
  discord_owner_id: string | null;
  discord_channel_id: string | null;
  summarize_over_tokens: number;
  history_max_tokens: number;
};

export type SettingsData = {
  values: Values;
  devices: { input: { id: number; name: string }[]; output: { id: number; name: string }[] };
  models: {
    asr: { model: string; engine?: string };
    tts_variants: { name: string; model: string; backend?: string }[];
    embedding: string;
    llm: { name: string; backend: string; model: string }[];
  };
  data_dir: string;
  characters: { id: string; name: string }[];
};

export function useSettings(companion: Companion) {
  const { api, fail, versions, linked } = companion;
  const [data, setData] = useState<SettingsData | null>(null);

  useEffect(() => {
    if (linked) api.get<SettingsData>("/api/settings").then(setData).catch(fail);
  }, [api, fail, linked, versions.all]);

  const change = useCallback(
    async (patch: Partial<Values>) => {
      // show the new value at once; take it back if it is refused
      setData((d) => (d ? { ...d, values: { ...d.values, ...patch } } : d));
      try {
        const r = await api.patch<{ values: Values }>("/api/settings", { values: patch });
        setData((d) => (d ? { ...d, values: r.values } : d));
      } catch (e) {
        fail(e);
        api.get<SettingsData>("/api/settings").then(setData).catch(fail);
      }
    },
    [api, fail],
  );

  return { data, change };
}
