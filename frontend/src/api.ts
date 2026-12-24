// Talking to the local backend: where it is, REST calls and the event stream.

export type Conn = { base: string; token: string };

export type Status = {
  delegation?: string;
  state: "idle" | "listening" | "thinking" | "speaking";
  voice: "off" | "loading" | "ready" | "error" | "designing";
  voice_error: string | null;
  mic: boolean;
  mic_error: string | null;
  mic_allowed: boolean;
  error: string | null;
  discord: {
    state: "off" | "no_owner" | "no_token" | "no_library" | "connecting" | "ready" | "error";
    detail: string | null;
  };
  music: {
    enabled: boolean;
    launch_error: string | null;
    connected: boolean;
    playing: boolean;
    name: string;
    artists: string[];
    logged_in: boolean;
    problem: string | null;
  };
};

export type Event =
  | ({ type: "status" } & Status)
  | { type: "user"; text: string; source: "text" | "voice" }
  | { type: "delta"; text: string }
  | {
      type: "turn";
      reply: string;
      interrupted: boolean;
      retracted: boolean;
      error: string | null;
      lang: string | null;
      timings: Record<string, number>;
    }
  | { type: "level"; value: number }
  | { type: "mouth"; value: number }
  | { type: "mood"; value: string }
  | { type: "vram"; used_mb: number; total_mb: number }
  | { type: "error"; message: string }
  | { type: "voices"; folder: string; error: string | null }
  | { type: "reload" }
  | { type: "memory" }
  | { type: "portraits" };

const KEY = "companion.connection";

/** In the desktop app the shell knows the port and token; in a browser they come with the address (#t=...). */
export async function findBackend(): Promise<Conn | null> {
  if ("__TAURI_INTERNALS__" in window) {
    const { invoke } = await import("@tauri-apps/api/core");
    try {
      const info = await invoke<{ port: number; token: string }>("backend_info");
      return { base: `http://127.0.0.1:${info.port}`, token: info.token };
    } catch {
      return null;
    }
  }
  const hash = new URLSearchParams(location.hash.slice(1));
  const token = hash.get("t");
  if (token) {
    const port = hash.get("p");
    const conn = { base: port ? `http://127.0.0.1:${port}` : location.origin, token };
    try {
      sessionStorage.setItem(KEY, JSON.stringify(conn));
    } catch {
      /* private window: the address keeps the token */
      return conn;
    }
    history.replaceState(null, "", location.pathname);
    return conn;
  }
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? "null");
  } catch {
    return null;
  }
}

export class Api {
  constructor(readonly conn: Conn) {}

  private async request(method: string, path: string, body?: unknown, raw?: Blob): Promise<Response> {
    const headers: Record<string, string> = { Authorization: `Bearer ${this.conn.token}` };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    let response: Response;
    try {
      response = await fetch(this.conn.base + path, {
        method,
        headers,
        body: raw ?? (body === undefined ? undefined : JSON.stringify(body)),
      });
    } catch {
      throw new Error("本体に接続できません");
    }
    if (!response.ok) {
      let detail = `${response.status}`;
      try {
        const data = await response.json();
        if (typeof data.detail === "string") detail = data.detail;
      } catch {
        /* no JSON body */
      }
      throw new Error(detail);
    }
    return response;
  }

  async get<T>(path: string): Promise<T> {
    return (await this.request("GET", path)).json();
  }
  async post<T = unknown>(path: string, body: unknown = {}): Promise<T> {
    return (await this.request("POST", path, body)).json();
  }
  async put<T = unknown>(path: string, body: unknown): Promise<T> {
    return (await this.request("PUT", path, body)).json();
  }
  async patch<T = unknown>(path: string, body: unknown): Promise<T> {
    return (await this.request("PATCH", path, body)).json();
  }
  async del<T = unknown>(path: string): Promise<T> {
    return (await this.request("DELETE", path)).json();
  }
  async upload(path: string, file: Blob): Promise<void> {
    await this.request("PUT", path, undefined, file);
  }
  /** Files behind the token (audio, images, exports) as an object URL. Revoke it when done. */
  async blobUrl(path: string): Promise<string> {
    return URL.createObjectURL(await (await this.request("GET", path)).blob());
  }

  /** A file behind the token as bytes (the 3D model). */
  async bytes(path: string): Promise<ArrayBuffer> {
    return (await this.request("GET", path)).arrayBuffer();
  }

  /** The event stream; reconnects by itself. Returns a function that closes it. */
  listen(onEvent: (e: Event) => void, onLink: (up: boolean) => void): () => void {
    let socket: WebSocket | null = null;
    let closed = false;
    let timer: number | undefined;
    const open = () => {
      socket = new WebSocket(this.conn.base.replace(/^http/, "ws") + "/ws");
      let first = true;
      socket.onopen = () => socket?.send(JSON.stringify({ token: this.conn.token }));
      socket.onmessage = (m) => {
        if (first) {
          first = false;
          onLink(true);
        }
        onEvent(JSON.parse(m.data));
      };
      socket.onclose = () => {
        onLink(false);
        if (!closed) timer = window.setTimeout(open, 1500);
      };
    };
    open();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      socket?.close();
    };
  }
}
