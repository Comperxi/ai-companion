// Only the upper body is shown, so everything below a cut line is thrown away before anything reaches the GPU:
// its triangles, vertices, textures that nothing else uses, and the physics of hair or cloth that went with it.
// The model file is not changed.
import { VRM, VRMUtils } from "@pixiv/three-vrm";
import * as THREE from "three";

/** Every texture a model's materials use, including those of shader materials (MToon). */
export function texturesOf(root: THREE.Object3D): Set<THREE.Texture> {
  const found = new Set<THREE.Texture>();
  root.traverse((o) => {
    const own = (o as THREE.Mesh).material;
    for (const material of own ? [own].flat() : []) {
      const uniforms = (material as THREE.ShaderMaterial).uniforms;
      const values = [...Object.values(material), ...Object.values(uniforms ?? {}).map((u) => u?.value)];
      for (const value of values) if (value instanceof THREE.Texture) found.add(value);
    }
  });
  return found;
}

// A tail hangs below the waist and curls back up: cutting it by height would leave its tip floating, so it goes whole.
const HANGS_BELOW = /whale_tail/i;

function meshesOf(root: THREE.Object3D): THREE.Mesh[] {
  const found: THREE.Mesh[] = [];
  root.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) found.push(o as THREE.Mesh);
  });
  return found;
}

/** Keep the triangles that reach above the height `cut` (in the pose the model was made in). */
function cutMesh(mesh: THREE.Mesh, cut: number): void {
  const geometry = mesh.geometry;
  const index = geometry.index;
  const position = geometry.attributes.position;
  if (!index) return;
  const point = new THREE.Vector3();
  const high = new Uint8Array(position.count);
  for (let i = 0; i < position.count; i++)
    high[i] = point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld).y >= cut ? 1 : 0;

  // an outlined material draws the same range twice: each range is filtered once and shared again
  const groups = geometry.groups.map((g) => ({ ...g }));
  const ranges = groups.length ? groups : [{ start: 0, count: index.count }];
  const moved = new Map<string, { start: number; count: number }>();
  const kept: number[] = [];
  for (const { start, count } of ranges) {
    const key = `${start}:${count}`;
    if (moved.has(key)) continue;
    const from = kept.length;
    for (let i = start; i + 2 < Math.min(start + count, index.count); i += 3) {
      const a = index.getX(i);
      const b = index.getX(i + 1);
      const c = index.getX(i + 2);
      if (high[a] || high[b] || high[c]) kept.push(a, b, c);
    }
    moved.set(key, { start: from, count: kept.length - from });
  }
  if (!kept.length) {
    mesh.removeFromParent();
    geometry.dispose();
    return;
  }
  const Indices = position.count > 65535 ? Uint32Array : Uint16Array;
  geometry.setIndex(new THREE.BufferAttribute(new Indices(kept), 1));
  geometry.clearGroups();
  for (const g of groups) {
    const range = moved.get(`${g.start}:${g.count}`)!;
    geometry.addGroup(range.start, range.count, g.materialIndex);
  }
}

/** Stop simulating hair, cloth or tail bones that no remaining vertex follows. */
function dropIdleSprings(vrm: VRM): void {
  const springs = vrm.springBoneManager;
  if (!springs) return;
  const followed = new Set<THREE.Object3D>();
  for (const mesh of meshesOf(vrm.scene)) {
    const skinned = mesh as THREE.SkinnedMesh;
    const { skinIndex, skinWeight } = skinned.geometry.attributes;
    if (!skinned.isSkinnedMesh || !skinIndex || !skinWeight) continue;
    for (let i = 0; i < skinIndex.count; i++)
      for (let k = 0; k < 4; k++)
        if (skinWeight.getComponent(i, k) > 0.01) followed.add(skinned.skeleton.bones[skinIndex.getComponent(i, k)]);
  }
  const moves = (bone: THREE.Object3D): boolean => followed.has(bone) || bone.children.some(moves);
  for (const joint of [...springs.joints]) if (!moves(joint.bone)) springs.deleteJoint(joint);
}

/** Remove everything below the height `cut`. Returns the number of triangles left. */
export function cutBelow(vrm: VRM, cut: number): number {
  vrm.scene.updateMatrixWorld(true);
  const before = texturesOf(vrm.scene);
  for (const mesh of meshesOf(vrm.scene)) {
    if (HANGS_BELOW.test(mesh.name) || HANGS_BELOW.test(mesh.parent?.name ?? "")) {
      mesh.removeFromParent();
      mesh.geometry.dispose();
    } else cutMesh(mesh, cut);
  }
  VRMUtils.removeUnnecessaryVertices(vrm.scene);
  dropIdleSprings(vrm);
  const used = new Set([...texturesOf(vrm.scene)].map((t) => t.source));
  for (const texture of before)
    if (!used.has(texture.source)) {
      (texture.source.data as ImageBitmap | undefined)?.close?.();
      texture.dispose();
    }
  return meshesOf(vrm.scene).reduce((sum, m) => sum + (m.geometry.index?.count ?? 0) / 3, 0);
}
