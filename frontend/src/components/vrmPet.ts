// Stroking the head with the pointer. This follows the pointer over the picture, says how much the head is being
// stroked right now and where, and lets a few hearts rise from the hand.
import * as THREE from "three";

const HEAD_UP = 0.1; // the middle of the head above the head bone, in metres
const HEAD_RADIUS = 0.15;
const ENOUGH = 2.2; // travel over the head (in head radii) before it counts: more than just passing across it
const KEEP_MS = 700; // still stroking this long after the last movement
const HEART_MS = 450;

export type Pet = {
  /** 0 (not touched) to 1, eased */
  amount: number;
  /** where the hand is, -1 (left edge of the head on the screen) to 1 (right edge) */
  side: number;
};

export class Petting {
  private amount = 0;
  private side = 0;
  private travelled = 0;
  private last: { x: number; y: number } | null = null;
  private movedAt = -Infinity;
  private heartAt = 0;
  private point = new THREE.Vector3();
  private edge = new THREE.Vector3();
  private readonly move: (e: PointerEvent) => void;
  private readonly leave: () => void;

  constructor(private element: HTMLElement, private camera: THREE.Camera, private head: THREE.Object3D) {
    this.move = (e) => this.follow(e);
    this.leave = () => {
      this.last = null;
      element.style.cursor = "";
    };
    element.addEventListener("pointermove", this.move);
    element.addEventListener("pointerleave", this.leave);
    element.addEventListener("pointercancel", this.leave);
  }

  /** The head as a circle on the picture, in CSS pixels. */
  circle(): { x: number; y: number; radius: number } {
    const { clientWidth: width, clientHeight: height } = this.element;
    this.head.getWorldPosition(this.point);
    this.point.y += HEAD_UP;
    this.edge.copy(this.point);
    this.edge.y += HEAD_RADIUS;
    this.point.project(this.camera);
    this.edge.project(this.camera);
    return {
      x: ((this.point.x + 1) / 2) * width,
      y: ((1 - this.point.y) / 2) * height,
      radius: (Math.abs(this.edge.y - this.point.y) / 2) * height,
    };
  }

  private follow(e: PointerEvent): void {
    const box = this.element.getBoundingClientRect();
    const at = { x: e.clientX - box.left, y: e.clientY - box.top };
    const head = this.circle();
    const over = Math.hypot(at.x - head.x, at.y - head.y) <= head.radius;
    this.element.style.cursor = over ? (this.travelled > ENOUGH ? "grabbing" : "grab") : "";
    if (!over) {
      this.last = null;
      return;
    }
    const now = performance.now();
    if (now - this.movedAt > KEEP_MS) this.travelled = 0;
    if (this.last) {
      this.travelled += Math.hypot(at.x - this.last.x, at.y - this.last.y) / head.radius;
      this.movedAt = now;
    }
    this.last = at;
    this.side = Math.max(-1, Math.min(1, (at.x - head.x) / head.radius));
    if (this.travelled > ENOUGH && now - this.heartAt > HEART_MS) {
      this.heartAt = now;
      this.heart(at.x, at.y);
    }
  }

  private heart(x: number, y: number): void {
    const heart = document.createElement("span");
    heart.className = "heart";
    heart.textContent = "♥";
    heart.setAttribute("aria-hidden", "true");
    heart.style.left = `${x + (Math.random() - 0.5) * 30}px`;
    heart.style.top = `${y - 12}px`;
    this.element.appendChild(heart);
    window.setTimeout(() => heart.remove(), 1200);
  }

  update(dt: number): Pet {
    const stroked = this.travelled > ENOUGH && performance.now() - this.movedAt < KEEP_MS;
    // quick to enjoy it, slower to let go
    this.amount += ((stroked ? 1 : 0) - this.amount) * Math.min(1, dt * (stroked ? 5 : 1.8));
    return { amount: this.amount, side: this.side };
  }

  dispose(): void {
    this.element.removeEventListener("pointermove", this.move);
    this.element.removeEventListener("pointerleave", this.leave);
    this.element.removeEventListener("pointercancel", this.leave);
    this.element.querySelectorAll(".heart").forEach((h) => h.remove());
    this.element.style.cursor = "";
  }
}
