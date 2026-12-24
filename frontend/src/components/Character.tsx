// The character: its 3D model if it has one and 3D is on; else the user's portraits if there are any. The drawn
// placeholder is a picture of the first character ("default") only. While anything is still being loaded, only
// words are shown, so that no other picture appears before the right one.
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { Companion } from "../useCompanion";
import { Values } from "../useSettings";

export const PORTRAIT_STATES = ["idle", "listening", "thinking", "speaking", "speaking_open"] as const;

const VrmView = lazy(() => import("./VrmView"));       // three.js is only loaded when a model is shown

export function Character({ companion, values }: { companion: Companion; values?: Values }) {
  const { api, status, mouth, mood, versions, linked, fail } = companion;
  // what has been read about one character: set in one go, so its pictures never mix with another's
  const [shown, setShown] = useState<{ id: string; model: boolean; images: Record<string, string> } | null>(null);
  const [broken, setBroken] = useState(false);
  const onError = useCallback((message: string) => {
    setBroken(true);
    fail(new Error(message));
  }, [fail]);
  // try the model again after it was switched off and on, or another character was chosen
  useEffect(() => setBroken(false), [shown?.id, values?.model_3d, values?.model_texture]);

  useEffect(() => {
    if (!linked) return;
    let gone = false;
    const urls: string[] = [];
    (async () => {
      const found: Record<string, string> = {};
      const info = await api.get<{ id: string; model: boolean; portraits: string[] }>("/api/character")
        .catch(() => null);
      for (const state of info?.portraits ?? []) {
        const url = await api.blobUrl(`/api/portraits/${state}`).catch(() => null);
        if (url) {
          urls.push(url);
          found[state] = url;
        }
      }
      if (!gone && info) setShown({ id: info.id, model: info.model, images: found });
    })();
    return () => {
      gone = true;
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [api, linked, versions.portraits, versions.all, values?.character]);

  // not known yet which character, or whether it is shown in 3D
  const known = shown && values && shown.id === values.character ? shown : null;
  let picture;
  if (!known || !values) {
    picture = <Loading text="読み込んでいます…" />;
  } else if (known.model && values.model_3d && !broken) {
    const wait = <Loading text="3Dモデルを読み込んでいます…" />;
    picture = (
      <Suspense fallback={wait}>
        <VrmView key={known.id} api={api} state={status.state} mouth={mouth} mood={mood}
          scale={values.model_scale} textureCap={values.model_texture} fallback={wait} onError={onError} />
      </Suspense>
    );
  } else {
    const open = status.state === "speaking" && mouth > 0.15;
    const image = (open && known.images.speaking_open) || known.images[status.state] || known.images.idle;
    picture = image ? <img src={image} alt="キャラクター" />
      : known.id === "default" ? <Placeholder state={status.state} mouth={mouth} />
      : <Loading text="表示する絵がありません" />;
  }
  return <div className={`character ${status.state}`}>{picture}</div>;
}

function Loading({ text }: { text: string }) {
  return (
    <p className="loading" role="status">
      {text}
    </p>
  );
}

function Placeholder({ state, mouth }: { state: string; mouth: number }) {
  // appearance from the character sheet: black hair with blue inside, blue-grey eyes, black hoodie
  const lids = state === "listening" ? 3 : state === "thinking" ? 8 : 10;
  const look = state === "thinking" ? -4 : 0;
  const open = state === "speaking" ? Math.min(14, mouth * 18) : 0;
  return (
    <svg viewBox="0 0 240 300" role="img" aria-label="キャラクター（仮の絵）">
      <path d="M48 300 C52 232 84 214 120 214 C156 214 188 232 192 300 Z" fill="#17181d" />
      <path d="M92 218 Q120 252 148 218" fill="none" stroke="#3a3d49" strokeWidth="3" />
      <path d="M42 150 C34 64 82 30 120 30 C166 30 208 66 198 156 L204 226 L170 206 L70 206 L36 228 Z" fill="#15161c" />
      <path d="M52 164 L48 214 L72 200 Z M188 164 L192 214 L168 200 Z" fill="#2b5fa8" />
      <ellipse cx="120" cy="134" rx="62" ry="70" fill="#f1dcd2" />
      <g className="eyes">
        <ellipse cx="94" cy="140" rx="12" ry="13" fill="#fff" />
        <ellipse cx="146" cy="140" rx="12" ry="13" fill="#fff" />
        <circle cx="94" cy={142 + look} r="8" fill="#6d86a3" />
        <circle cx="146" cy={142 + look} r="8" fill="#6d86a3" />
        <circle cx="94" cy={142 + look} r="3.5" fill="#22303f" />
        <circle cx="146" cy={142 + look} r="3.5" fill="#22303f" />
        <rect className="lid" x="79" y="124" width="30" height={lids} fill="#f1dcd2" />
        <rect className="lid" x="131" y="124" width="30" height={lids} fill="#f1dcd2" />
        <path d={`M81 ${124 + lids} H107 M133 ${124 + lids} H159`} stroke="#22242c" strokeWidth="3" strokeLinecap="round" />
      </g>
      <path d="M56 132 C58 70 96 56 124 58 C160 58 188 84 186 134 C170 112 158 100 150 90 C146 108 134 118 122 122 C126 108 124 96 120 88 C108 112 84 124 56 132 Z" fill="#15161c" />
      <path d="M150 90 C158 102 170 112 186 134 C184 108 170 90 150 90 Z" fill="#2b5fa8" opacity="0.75" />
      {open > 1 ? (
        <ellipse cx="120" cy="178" rx="9" ry={open / 2} fill="#7a3d45" />
      ) : (
        <path d="M110 178 Q120 181 130 178" fill="none" stroke="#9a6a68" strokeWidth="3" strokeLinecap="round" />
      )}
    </svg>
  );
}
