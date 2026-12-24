// The conversation as the screen sees it, built from the backend's events.
import { useCallback, useEffect, useRef, useState } from "react";
import { Api, Event, Status } from "./api";

export type Bubble = {
  key: number;
  role: "user" | "assistant";
  text: string;
  pending?: boolean;
  note?: string;
};

type Stored = { id: number; role: "user" | "assistant"; content: string };

export type Companion = ReturnType<typeof useCompanion>;

const OFFLINE: Status = {
  state: "idle",
  voice: "off",
  voice_error: null,
  mic: false,
  mic_error: null,
  mic_allowed: true,
  error: null,
  discord: { state: "off", detail: null },
  music: {
    enabled: false,
    launch_error: null,
    connected: false,
    playing: false,
    name: "",
    artists: [],
    logged_in: false,
    problem: null,
  },
};

export function useCompanion(api: Api) {
  const [bubbles, setBubbles] = useState<Bubble[]>([]);
  const [status, setStatus] = useState<Status>(OFFLINE);
  const [linked, setLinked] = useState(false);
  const [level, setLevel] = useState(0);
  const [mouth, setMouth] = useState(0);
  const [mood, setMood] = useState<string | null>(null);     // the face that goes with the current reply
  const moodTimer = useRef<number | undefined>(undefined);
  const [vram, setVram] = useState<{ used_mb: number; total_mb: number } | null>(null);
  const [timings, setTimings] = useState<Record<string, number>[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [versions, setVersions] = useState({ memory: 0, voices: 0, portraits: 0, all: 0 });
  const next = useRef(1);
  // the bubbles of the turn in progress
  const turn = useRef<{ user?: number; reply?: number }>({});
  const mouthTimer = useRef<number | undefined>(undefined);

  const fail = useCallback((e: unknown) => setProblem(e instanceof Error ? e.message : String(e)), []);

  const loadHistory = useCallback(async () => {
    try {
      const rows = await api.get<Stored[]>("/api/history?limit=200");
      turn.current = {};
      setBubbles(rows.map((m) => ({ key: next.current++, role: m.role, text: m.content })));
    } catch {
      /* not ready yet: a "reload" event follows */
    }
  }, [api]);

  useEffect(() => {
    const bump = (k: keyof typeof versions) => setVersions((v) => ({ ...v, [k]: v[k] + 1 }));
    const on = (e: Event) => {
      switch (e.type) {
        case "status":
          setStatus(e);
          if (!e.mic) setLevel(0);
          break;
        case "user": {
          window.clearTimeout(moodTimer.current);
          setMood(null);
          const key = next.current++;
          turn.current = { user: key };
          setBubbles((b) => [...b, { key, role: "user", text: e.text }]);
          break;
        }
        case "delta": {
          let key = turn.current.reply;
          if (key === undefined) {
            key = next.current++;
            turn.current.reply = key;
          }
          const k = key;
          setBubbles((b) =>
            b.some((x) => x.key === k)
              ? b.map((x) => (x.key === k ? { ...x, text: x.text + e.text } : x))
              : [...b, { key: k, role: "assistant", text: e.text, pending: true }],
          );
          break;
        }
        case "turn": {
          const { user, reply } = turn.current;
          turn.current = {};
          setMouth(0);
          window.clearTimeout(moodTimer.current);
          moodTimer.current = window.setTimeout(() => setMood(null), 3000);   // linger a moment
          if (Object.keys(e.timings).length) setTimings((t) => [e.timings, ...t].slice(0, 10));
          setBubbles((b) => {
            if (e.retracted) return b.filter((x) => x.key !== user && x.key !== reply);
            const note = e.error ? `エラー: ${e.error}` : e.interrupted ? "中断" : undefined;
            if (reply === undefined) {
              if (user === undefined || !note) return b;
              return b.map((x) => (x.key === user ? { ...x, note } : x));
            }
            return b
              .map((x) => (x.key === reply ? { ...x, text: e.reply, pending: false, note } : x))
              .filter((x) => x.key !== reply || x.text);
          });
          break;
        }
        case "level":
          setLevel(e.value);
          break;
        case "mouth":
          setMouth(e.value);
          window.clearTimeout(mouthTimer.current);
          mouthTimer.current = window.setTimeout(() => setMouth(0), 160);
          break;
        case "mood":
          window.clearTimeout(moodTimer.current);
          setMood(e.value);
          break;
        case "vram":
          setVram(e);
          break;
        case "error":
          setProblem(e.message);
          break;
        case "reload":
          loadHistory();
          bump("all");
          break;
        case "memory":
          bump("memory");
          break;
        case "voices":
          if (e.error) setProblem(e.error);
          bump("voices");
          break;
        case "portraits":
          bump("portraits");
          break;
      }
    };
    return api.listen(on, (up) => {
      setLinked(up);
      if (up) loadHistory();
    });
  }, [api, loadHistory]);

  const send = useCallback(
    (text: string) => api.post("/api/text", { text }).catch(fail),
    [api, fail],
  );
  const stop = useCallback(() => api.post("/api/stop").catch(fail), [api, fail]);

  return { api, bubbles, status, linked, level, mouth, mood, vram, timings, problem, setProblem, versions, send, stop, fail };
}
