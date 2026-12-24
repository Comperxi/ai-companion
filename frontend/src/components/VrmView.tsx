// The character as a 3D model (VRM), upper body: loaded once, then posed every frame from what the conversation
// is doing. Everything that costs GPU is limited here: only the upper body exists (vrmTrim.ts), 30 frames a
// second, shrunk textures, nothing drawn while hidden.
// This file and three.js are loaded only when a character with a model is shown.
import { VRM, VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { ReactNode, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Api, Status } from "../api";
import { keepHairOut } from "./vrmBody";
import { Motion } from "./vrmMotion";
import { Petting } from "./vrmPet";
import { cutBelow, texturesOf } from "./vrmTrim";

const FRAME_MS = 1000 / 30;
const FOV = 22;
const FACES = ["happy", "angry", "sad", "relaxed", "surprised"] as const;

type Props = {
  api: Pick<Api, "bytes">;
  nodAt?: number;
  yielding?: boolean;
  state: Status["state"];
  mouth: number;
  mood: string | null;
  scale: number;
  textureCap: number;
  fallback: ReactNode; // shown until the model is on screen
  onError: (message: string) => void;
};

/** Make large images smaller before they reach the GPU (the file is not changed). Returns the largest size left. */
async function shrinkTextures(root: THREE.Object3D, cap: number): Promise<number> {
  const textures = texturesOf(root);
  let largest = 0;
  const sources = new Set([...textures].map((t) => t.source));
  for (const source of sources) {
    const image = source.data as ImageBitmap | undefined;
    if (!image?.width) continue;
    const side = Math.max(image.width, image.height);
    largest = Math.max(largest, Math.min(side, cap));
    if (side <= cap) continue;
    source.data = await createImageBitmap(image, {
      resizeWidth: Math.max(1, Math.round((image.width * cap) / side)),
      resizeHeight: Math.max(1, Math.round((image.height * cap) / side)),
      resizeQuality: "high",
      premultiplyAlpha: "none",
      colorSpaceConversion: "none",
    });
    source.needsUpdate = true;
    image.close?.();
  }
  textures.forEach((t) => (t.needsUpdate = true));
  return largest;
}

export default function VrmView(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef(props); // what the frame loop reads, without reloading the model
  live.current = props;
  const resize = useRef<() => void>(() => {});
  const [ready, setReady] = useState(false);
  const { api, textureCap, scale } = props;

  useEffect(() => resize.current(), [scale]);

  useEffect(() => {
    const element = host.current!;
    let gone = false;
    let vrm: VRM | null = null;
    let frame = 0;
    let stopTauri: (() => void) | undefined;
    setReady(false);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    } catch {
      live.current.onError("この環境では3D表示を使えません");
      return;
    }
    renderer.domElement.setAttribute("role", "img");
    renderer.domElement.setAttribute("aria-label", "キャラクター（3D）");
    element.appendChild(renderer.domElement);
    const lost = () => !gone && live.current.onError("3D表示が止まりました（GPUの接続が切れました）");
    renderer.domElement.addEventListener("webglcontextlost", lost);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 30);
    const light = new THREE.DirectionalLight(0xffffff, Math.PI * 0.9);
    light.position.set(0.5, 1, 1.5);
    scene.add(light, new THREE.AmbientLight(0xffffff, 0.35));
    const gaze = new THREE.Object3D(); // what the eyes follow: the viewer, or a little above while thinking
    scene.add(gaze);
    // what is shown, in the model's units: from just under the waist to just over the head
    const view = { x: 0, z: 0, bottom: 0.8, height: 0.9, width: 0.7 };

    resize.current = () => {
      const width = Math.max(1, element.clientWidth);
      const height = Math.max(1, element.clientHeight);
      renderer.setPixelRatio(Math.min(3, window.devicePixelRatio * live.current.scale));
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      const half = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      // fit its height, or its width in a narrow frame. The lower edge stays where the body was cut off:
      // spare room goes above the head.
      const tall = Math.max(view.height, view.width / camera.aspect);
      const middle = view.bottom + tall / 2;
      camera.position.set(view.x, middle, view.z + tall / 2 / half);
      camera.lookAt(view.x, middle, view.z);
      camera.updateProjectionMatrix();
    };
    const watcher = new ResizeObserver(() => resize.current());
    watcher.observe(element);

    // ---- one frame ----------------------------------------------------------------------------
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 1;
    const weights: Record<string, number> = {};
    let drawn = 0;
    let time = 0;
    let motion: Motion | null = null;
    let followChest = () => {};
    let petting: Petting | null = null;
    let frames = 0;
    let blinkAt = 2;
    let mouth = 0;

    const pose = (dt: number) => {
      const model = vrm!;
      const { state, mouth: level, mood } = live.current;
      const ease = (name: string, target: number, rate: number) => {
        const now = weights[name] ?? 0;
        return (weights[name] = now + (target - now) * Math.min(1, dt * rate));
      };
      const pet = petting?.update(dt) ?? { amount: 0, side: 0 };
      const phase = (performance.now() - (live.current.nodAt ?? -1000)) / 480;
      const nod = state === "listening" && phase >= 0 && phase < 1 ? 0.2 * Math.sin(Math.PI * phase) ** 2 : 0;
      motion!.update(dt, { state, mood, pet, nod });
      element.dataset.pet = pet.amount.toFixed(2);
      element.dataset.gesture = motion!.doing;
      gaze.position.copy(camera.position);
      gaze.position.y += ease("up", state === "thinking" ? 1.6 : 0, 5);

      const face = model.expressionManager;
      if (!face) return;
      const talking = state === "speaking";
      for (const name of FACES) {
        // weaker while talking: the mood has a mouth shape of its own, and the lips must stay readable
        let target = mood === name ? (talking ? 0.45 : 0.8) : 0;
        if (!mood && state === "listening" && name === "surprised") target = 0.15;
        // being stroked: a contented smile takes over (with the eyes closed, below)
        target *= 1 - pet.amount;
        if (name === "happy") target += pet.amount * 0.6;
        face.setValue(name, ease(name, target, 6));
      }
      // the loudness of the voice, opened up so that quiet syllables show too
      const open = talking && level > 0.03 ? Math.min(1, Math.sqrt(level) * 1.15) : 0;
      mouth += (open - mouth) * Math.min(1, dt * 24);
      if (live.current.yielding) mouth = 0;
      const turn = 0.5 + 0.5 * Math.sin(time * 9); // the shape wanders between "a", "i" and "o"
      face.setValue("aa", mouth * (0.65 + 0.35 * turn));
      face.setValue("ih", mouth * 0.25 * (1 - turn));
      face.setValue("oh", mouth * 0.2 * turn);
      if (time > blinkAt + 0.16) blinkAt = time + 2 + Math.random() * 4;
      const closing = time < blinkAt ? 0 : Math.sin((Math.PI * (time - blinkAt)) / 0.16);
      // a smiling face already narrows the eyes
      face.setValue("blink", Math.max(Math.max(0, closing) * (1 - (weights.happy ?? 0)), pet.amount * 0.85));
      element.dataset.aa = (face.getValue("aa") ?? 0).toFixed(2);
      element.dataset.face = FACES.find((name) => (weights[name] ?? 0) > 0.3) ?? "";
      element.dataset.mouth = mouth.toFixed(2);
    };

    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      if (now - drawn < FRAME_MS - 2) return;
      const dt = Math.min(0.1, drawn ? (now - drawn) / 1000 : 0);
      drawn = now;
      time += dt;
      pose(dt);
      vrm!.update(dt);
      followChest();
      renderer.render(scene, camera);
      element.dataset.frames = String(++frames);
    };

    // nothing is drawn while the window is hidden, minimised or in the tray
    let shellHidden = false;
    const run = () => {
      const wanted = vrm !== null && !gone && !document.hidden && !shellHidden;
      if (wanted && !frame) {
        drawn = 0;
        frame = requestAnimationFrame(tick);
      } else if (!wanted && frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
    };
    document.addEventListener("visibilitychange", run);
    if ("__TAURI_INTERNALS__" in window)
      import("@tauri-apps/api/event").then(async ({ listen }) => {
        const unlisten = await listen<boolean>("window-visible", (e) => {
          shellHidden = !e.payload;
          run();
        });
        if (gone) unlisten();
        else stopTauri = unlisten;
      });

    // ---- loading ------------------------------------------------------------------------------
    (async () => {
      const bytes = await api.bytes("/api/model");
      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));
      const gltf = await loader.parseAsync(bytes, "");
      const loaded = gltf.userData.vrm as VRM | undefined;
      if (!loaded) throw new Error("VRMのモデルではありません");
      if (gone) return VRMUtils.deepDispose(loaded.scene);
      VRMUtils.rotateVRM0(loaded); // older models face away
      loaded.scene.updateMatrixWorld(true);
      const top = new THREE.Box3().setFromObject(loaded.scene).max.y;
      const hips = new THREE.Vector3();
      const bone = loaded.humanoid.getRawBoneNode("hips");
      if (!bone) throw new Error("腰の骨がありません");
      bone.getWorldPosition(hips);
      const torso = top - hips.y; // from the hips to the top of the head
      Object.assign(view, {
        x: hips.x, z: hips.z, bottom: hips.y - torso * 0.02, height: torso * 1.08, width: torso * 0.86,
      });
      // below the lower edge, with room for the body to move, nothing is needed
      element.dataset.triangles = String(cutBelow(loaded, view.bottom - torso * 0.16));
      element.dataset.textureMax = String(await shrinkTextures(loaded.scene, textureCap));
      if (gone) return VRMUtils.deepDispose(loaded.scene);
      loaded.scene.traverse((o) => (o.frustumCulled = false));
      followChest = keepHairOut(loaded);
      // the model's moods cancel its mouth shapes; with a mood on every reply the lips would hardly move
      for (const name of FACES) {
        const expression = loaded.expressionManager?.getExpression(name);
        if (expression) expression.overrideMouth = "none";
        if (expression && name === "happy") expression.overrideBlink = "none"; // so the eyes can close with it
      }
      scene.add(loaded.scene);
      motion = new Motion(loaded, calm);
      const head = loaded.humanoid.getRawBoneNode("head");
      if (head) petting = new Petting(element, camera, head);
      if (loaded.lookAt) loaded.lookAt.target = gaze;
      vrm = loaded;
      resize.current();
      setReady(true);
      run();
    })().catch((e) => {
      if (!gone) live.current.onError(`3Dモデルを読み込めません: ${e instanceof Error ? e.message : e}`);
    });

    return () => {
      gone = true;
      run();
      stopTauri?.();
      document.removeEventListener("visibilitychange", run);
      watcher.disconnect();
      petting?.dispose();
      resize.current = () => {};
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      if (vrm) VRMUtils.deepDispose(vrm.scene);
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [api, textureCap]);

  return (
    <>
      {!ready && props.fallback}
      <div ref={host} className="vrm" data-ready={ready} />
    </>
  );
}
