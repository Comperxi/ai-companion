// Small form pieces shared by the settings tabs.
import { ReactNode, useEffect, useState } from "react";

export function Row({ label, help, children }: { label: string; help?: string; children: ReactNode }) {
  return (
    <div className="row">
      <div>
        <span>{label}</span>
        {help && <small>{help}</small>}
      </div>
      <div className="control">{children}</div>
    </div>
  );
}

export function Toggle({ value, onChange, label }: { value: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <input type="checkbox" role="switch" aria-label={label} checked={value}
      onChange={(e) => onChange(e.target.checked)} />
  );
}

/** A slider that reports its value when released, not while it is dragged. */
export function Slider({ value, min, max, step, unit = "", label, onChange }: {
  value: number; min: number; max: number; step: number; unit?: string; label: string; onChange: (v: number) => void;
}) {
  const [shown, setShown] = useState(value);
  useEffect(() => setShown(value), [value]);
  const done = () => shown !== value && onChange(shown);
  return (
    <>
      <input type="range" aria-label={label} min={min} max={max} step={step} value={shown}
        onChange={(e) => setShown(Number(e.target.value))}
        onPointerUp={done} onKeyUp={done} onBlur={done} />
      <output>
        {shown}
        {unit}
      </output>
    </>
  );
}

/** A button that asks once more before doing something that cannot be undone. */
export function Confirm({ label, confirm, onConfirm, disabled }: {
  label: string; confirm: string; onConfirm: () => void; disabled?: boolean;
}) {
  const [asking, setAsking] = useState(false);
  if (!asking)
    return (
      <button disabled={disabled} onClick={() => setAsking(true)}>
        {label}
      </button>
    );
  return (
    <span className="confirm">
      <span>{confirm}</span>
      <button className="danger" onClick={() => { setAsking(false); onConfirm(); }}>
        はい
      </button>
      <button onClick={() => setAsking(false)}>いいえ</button>
    </span>
  );
}
