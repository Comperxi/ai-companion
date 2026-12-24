// How the model carries itself. Every frame a target pose is put together from what is going on (state of the
// conversation, mood of the reply, now and then a small gesture of its own); the bones ease towards it, and quick
// movements (breathing, swaying, nodding) are laid on top.
import { VRM } from "@pixiv/three-vrm";
import { Status } from "../api";
import { Pet } from "./vrmPet";

type Bone = Parameters<VRM["humanoid"]["getNormalizedBoneNode"]>[0];
type Turn = [number, number, number];
type Pose = Partial<Record<Bone, Turn>>;

export type Scene = { state: Status["state"]; mood: string | null; pet: Pet; nod?: number };

/** One arm, described for the left side; the right side is its mirror image. */
function arm(side: "left" | "right", upper: Turn, lower: Turn, hand: Turn = [0, 0, -0.08]): Pose {
  const m = ([x, y, z]: Turn): Turn => (side === "left" ? [x, y, z] : [x, -y, -z]);
  return {
    [`${side}UpperArm`]: m(upper),
    [`${side}LowerArm`]: m(lower),
    [`${side}Hand`]: m(hand),
  } as Pose;
}

// Arms. In the model's own pose they stick out sideways: z lowers them, a negative x brings them forward,
// a negative y of the lower arm bends the elbow, its z bends towards the body.
const ARMS = {
  rest: (s: "left" | "right") => arm(s, [0.02, 0, -1.22], [0, -0.32, -0.06]),
  front: (s: "left" | "right") => arm(s, [-0.12, 0.1, -1.2], [0, -0.85, -0.5], [0, -0.1, -0.15]),
  behind: (s: "left" | "right") => arm(s, [0.32, 0, -1.28], [0, 0.35, -0.42]),
  chest: (s: "left" | "right") => arm(s, [-0.2, 0.15, -1.2], [-0.3, -2.05, -0.55], [0, -0.2, -0.1]),
  chin: (s: "left" | "right") => arm(s, [-0.54, 0.42, -1.16], [-0.2, -2.4, -0.45], [0, -0.25, 0]),
  open: (s: "left" | "right") => arm(s, [-0.2, 0, -1.14], [0, -1.35, 0.2], [0, 0, 0.05]),
  wave: (s: "left" | "right") => arm(s, [-0.5, 0.2, -1.0], [-0.3, -2.4, 0.45], [0, 0, 0]),
  hips: (s: "left" | "right") => arm(s, [0.12, -0.25, -0.88], [0, -0.35, -1.45], [0, 0, -0.35]),
  up: (s: "left" | "right") => arm(s, [-0.4, 0.05, -1.0], [-0.5, -1.9, -0.15], [0, -0.1, 0.1]),
};
type Arm = keyof typeof ARMS;

type Gesture = {
  left?: Arm;
  right?: Arm;
  body?: Pose;
  seconds: number;
};

// small things it does by itself while nothing happens
const IDLE: Record<string, Gesture> = {
  tilt: { body: { head: [0.02, 0.05, 0.17], neck: [0, 0, 0.05] }, seconds: 3 },
  glance: { body: { head: [-0.02, 0.27, -0.04], chest: [0, 0.06, 0] }, seconds: 2.6 },
  glanceBack: { body: { head: [0.05, -0.25, 0.05], chest: [0, -0.06, 0] }, seconds: 2.6 },
  hands: { left: "front", right: "front", body: { head: [0.03, 0, -0.1] }, seconds: 5 },
  behind: { left: "behind", right: "behind", body: { spine: [0.07, 0, 0], head: [-0.06, 0, 0.1] }, seconds: 5 },
  heart: { right: "chest", body: { head: [0.04, -0.08, -0.12] }, seconds: 3.5 },
  lean: { body: { spine: [0.05, 0.1, -0.07], chest: [0.03, 0.05, -0.03], head: [0, -0.08, 0.13] }, seconds: 4 },
  wave: { right: "wave", body: { head: [0, 0, -0.1] }, seconds: 2.8 },
};
const IDLE_ODDS: [string, number][] = [["tilt", 3], ["glance", 2], ["glanceBack", 2], ["hands", 3], ["behind", 2],
  ["heart", 1], ["lean", 3], ["wave", 0.5]];

// while talking
// (no gesture here bends the body forward and back: repeated while talking that reads as bobbing)
const TALK: Gesture[] = [
  { right: "open", body: { head: [0, -0.06, -0.06] }, seconds: 4 },
  { left: "open", body: { head: [0, 0.06, 0.06] }, seconds: 4 },
  { left: "open", right: "open", seconds: 3.5 },
  { right: "chest", body: { head: [0, 0, -0.1] }, seconds: 4.5 },
  { left: "front", right: "front", body: { head: [0, 0.1, 0.08] }, seconds: 4.5 },
  { body: { spine: [0, -0.08, 0.04], head: [0, 0.1, -0.1] }, seconds: 3.5 },
];

// the body that goes with a mood; its arms win over those of a gesture
const MOODS: Record<string, Omit<Gesture, "seconds">> = {
  happy: { left: "chest", right: "chest", body: { head: [0, 0, 0.13] } },
  sad: { left: "front", right: "front", body: {
    spine: [0.09, 0, 0], chest: [0.07, 0, 0], neck: [0.1, 0, 0], head: [0.2, 0.05, 0.08],
    leftShoulder: [0, 0, -0.1], rightShoulder: [0, 0, 0.1] } },
  angry: { left: "hips", right: "hips", body: {
    spine: [0.02, -0.12, 0], chest: [0.03, -0.08, 0], head: [-0.06, 0.34, -0.1],
    leftShoulder: [0, 0, 0.09], rightShoulder: [0, 0, -0.09] } },
  surprised: { left: "up", right: "up", body: {
    spine: [-0.09, 0, 0], neck: [-0.04, 0, 0], head: [-0.1, 0, 0],
    leftShoulder: [0, 0, 0.12], rightShoulder: [0, 0, -0.12] } },
  relaxed: { body: { spine: [0, 0.03, 0.05], head: [-0.02, 0, 0.14] } },
};

const STATES: Partial<Record<Status["state"], Omit<Gesture, "seconds">>> = {
  listening: { left: "front", right: "front", body: { spine: [0.08, 0, 0], head: [0.03, 0, 0.15] } },
  thinking: { left: "front", right: "chin", body: { chest: [0, 0.07, 0], head: [-0.1, -0.1, -0.13] } },
};

/** Fingers lightly curled, as a relaxed hand is. */
function fingers(): Pose {
  const pose: Pose = {};
  for (const side of ["left", "right"] as const) {
    const sign = side === "left" ? -1 : 1;
    ["Index", "Middle", "Ring", "Little"].forEach((finger, i) => {
      ["Proximal", "Intermediate", "Distal"].forEach((joint, k) => {
        pose[`${side}${finger}${joint}` as Bone] = [0, 0, sign * ([0.24, 0.34, 0.2][k] + i * 0.05)];
      });
    });
    pose[`${side}ThumbProximal` as Bone] = [0, sign * -0.15, 0];
  }
  return pose;
}

const between = (low: number, high: number) => low + Math.random() * (high - low);

export class Motion {
  private current = new Map<Bone, Turn>();
  private gesture: { name: string; of: Gesture; until: number } | null = null;
  private nextIdle = 2.5;
  private time = 0;
  private lookAt: [number, number] = [0, 0]; // where the head wanders to: yaw, pitch
  private nextLook = 1;
  /** What it is doing right now, for checking. */
  doing = "";

  constructor(private vrm: VRM, private calm: number) {}

  private pick(scene: Scene): Gesture | null {
    const t = this.time;
    if (this.gesture && t > this.gesture.until) this.gesture = null;
    const talking = scene.state === "speaking";
    // a gesture of one kind does not carry over into the other
    if (this.gesture && talking !== this.gesture.name.startsWith("talk")) this.gesture = null;
    if (!this.gesture && talking) {
      const i = Math.floor(Math.random() * TALK.length);
      this.gesture = { name: `talk${i}`, of: TALK[i], until: t + TALK[i].seconds * between(0.8, 1.2) };
    } else if (!this.gesture && scene.state === "idle" && !scene.mood && t > this.nextIdle && this.calm) {
      let roll = Math.random() * IDLE_ODDS.reduce((sum, [, odds]) => sum + odds, 0);
      const name = IDLE_ODDS.find(([, odds]) => (roll -= odds) <= 0)?.[0] ?? "tilt";
      this.gesture = { name, of: IDLE[name], until: t + IDLE[name].seconds };
      this.nextIdle = this.gesture.until + between(2, 6);
    }
    return this.calm ? (this.gesture?.of ?? null) : null;
  }

  update(dt: number, scene: Scene): void {
    this.time += dt;
    const t = this.time;
    const calm = this.calm;
    const petted = scene.pet.amount;
    // a gesture of its own would pull the head away from the hand
    if (petted > 0.2) {
      this.gesture = null;
      this.nextIdle = Math.max(this.nextIdle, t + 2);
    }
    const gesture = this.pick(scene);
    const mood = scene.mood ? MOODS[scene.mood] : undefined;
    const state = STATES[scene.state];

    // ---- the pose to move towards -------------------------------------------------------------
    const target: Pose = {
      ...fingers(),
      hips: [0, 0, 0],
      spine: [0, 0, 0],
      chest: [0, 0, 0],
      neck: [0, 0, 0],
      head: [0, 0, 0],
      leftShoulder: [0, 0, -0.03],
      rightShoulder: [0, 0, 0.03],
    };
    for (const side of ["left", "right"] as const) {
      const chosen: Arm = mood?.[side] ?? state?.[side] ?? gesture?.[side] ?? "rest";
      Object.assign(target, ARMS[chosen](side));
    }
    for (const layer of [state?.body, mood?.body, gesture?.body])
      for (const [bone, add] of Object.entries(layer ?? {}) as [Bone, Turn][]) {
        const base = target[bone] ?? [0, 0, 0];
        target[bone] = [base[0] + add[0], base[1] + add[1], base[2] + add[2]];
      }
    if (t > this.nextLook) {
      const still = scene.state !== "idle";
      this.lookAt = [between(-0.14, 0.14) * (still ? 0.3 : 1), between(-0.05, 0.06) * (still ? 0.3 : 1)];
      this.nextLook = t + between(1.5, 4);
    }
    const head = target.head!;
    // while stroked the head stops wandering, bows a little and leans into the hand
    const free = (1 - petted) * calm;
    target.head = [head[0] * (1 - petted * 0.6) + (this.lookAt[1] + (scene.nod ?? 0)) * free + petted * 0.13,
      head[1] * (1 - petted * 0.7) + this.lookAt[0] * free,
      head[2] * (1 - petted * 0.7) - scene.pet.side * petted * 0.17];
    const neck = target.neck!;
    target.neck = [neck[0] + petted * 0.04, neck[1], neck[2] - scene.pet.side * petted * 0.06];
    if (petted > 0.5) Object.assign(target, ARMS.front("left"), ARMS.front("right"));

    // ---- ease towards it, then add what moves quickly -----------------------------------------
    const quick = scene.mood === "surprised" ? 6 : scene.mood === "sad" ? 2.2 : 3;
    const ease = Math.min(1, dt * quick);
    const slow = scene.mood === "sad" ? 0.55 : 1;
    const breath = Math.sin(t * 1.8 * slow) * calm;
    const sway = Math.sin(t * 0.9 * slow) * calm;
    const drift = Math.sin(t * 0.37 + 1.3) * calm;
    const wave = this.gesture?.name === "wave" ? Math.sin(t * 9) * calm : 0;
    // nothing here follows the voice or moves up and down quickly: it looked like shaking
    const added: Pose = {
      hips: [0, sway * 0.09 + drift * 0.05, sway * 0.035],
      spine: [breath * 0.016, -sway * 0.04, -sway * 0.045],
      chest: [breath * 0.028, drift * 0.035, -sway * 0.012],
      neck: [0, 0, sway * 0.015],
      head: [-breath * 0.008, 0, drift * 0.04],
      leftShoulder: [0, 0, breath * 0.015],
      rightShoulder: [0, 0, -breath * 0.015],
      leftUpperArm: [Math.sin(t * 0.9 + 0.6) * 0.03 * calm, 0, -breath * 0.025 + sway * 0.03],
      rightUpperArm: [Math.sin(t * 0.9 + 2.2) * 0.03 * calm, 0, breath * 0.025 + sway * 0.03],
      leftLowerArm: [0, -Math.sin(t * 1.3) * 0.04 * calm, 0],
      rightLowerArm: [0, Math.sin(t * 1.1) * 0.04 * calm, wave * 0.3],
      rightHand: [0, 0, wave * 0.3],
    };
    for (const [bone, goal] of Object.entries(target) as [Bone, Turn][]) {
      const now = this.current.get(bone) ?? [...(ARMS.rest(bone.startsWith("right") ? "right" : "left")[bone] ?? goal)];
      const next = now.map((v, i) => v + (goal[i] - v) * ease) as Turn;
      this.current.set(bone, next);
      const extra = added[bone] ?? [0, 0, 0];
      this.vrm.humanoid.getNormalizedBoneNode(bone)?.rotation.set(
        next[0] + extra[0], next[1] + extra[1], next[2] + extra[2]);
    }
    const hips = this.vrm.humanoid.getNormalizedBoneNode("hips");
    if (hips) hips.position.x = sway * 0.012;
    this.doing = this.gesture?.name ?? "";
  }
}
