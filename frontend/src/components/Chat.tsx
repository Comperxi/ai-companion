import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { Companion } from "../useCompanion";

export function Chat({ companion, readAloud, onReadAloud }: {
  companion: Companion;
  readAloud: boolean;
  onReadAloud: (v: boolean) => void;
}) {
  const { bubbles, status, send, stop, linked } = companion;
  const [text, setText] = useState("");
  const log = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    if (stick.current) log.current?.scrollTo({ top: log.current.scrollHeight });
  }, [bubbles]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const value = text.trim();
    if (!value || !linked) return;
    stick.current = true;
    setText("");
    send(value);
  };
  const key = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter sends; Shift+Enter and the Enter that confirms a Japanese conversion do not
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
  };
  const busy = status.state === "thinking" || status.state === "speaking";

  return (
    <section className="chat">
      <div
        className="log"
        ref={log}
        aria-live="polite"
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }}
      >
        {!bubbles.length && <p className="empty">話しかけるか、下の欄に入力してください。</p>}
        {bubbles.map((b) => (
          <div key={b.key} className={`bubble ${b.role}${b.pending ? " pending" : ""}`}>
            <p>{b.text}</p>
            {b.note && <small>{b.note}</small>}
          </div>
        ))}
      </div>
      <form className="input" onSubmit={submit}>
        <textarea
          rows={2}
          value={text}
          placeholder="メッセージ（Enterで送信）"
          aria-label="メッセージ"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={key}
        />
        <div className="actions">
          <label>
            <input type="checkbox" checked={readAloud} onChange={(e) => onReadAloud(e.target.checked)} />
            読み上げ
          </label>
          <button type="button" onClick={stop} disabled={!busy}>
            停止
          </button>
          <button type="submit" className="primary" disabled={!text.trim() || !linked}>
            送信
          </button>
        </div>
      </form>
    </section>
  );
}
