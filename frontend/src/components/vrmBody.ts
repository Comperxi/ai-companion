// Keeps the hair outside the body. The model's own colliders cover the head and part of the chest; its long hair
// still sinks into the waist, the shoulders, the arms (which move now) and the front of the chest, so:
//  - those get colliders of their own, which steer the physics;
//  - the physics only knows a few points along each strand, so the drawing itself also moves any hair vertex
//    that would be inside the chest out to its surface (a few lines added to the hair's vertex shader).
import {
  VRM, VRMSpringBoneCollider, VRMSpringBoneColliderShapeCapsule, VRMSpringBoneColliderShapeSphere,
} from "@pixiv/three-vrm";
import * as THREE from "three";

type Bone = Parameters<VRM["humanoid"]["getRawBoneNode"]>[0];

// capsules from one bone to the next, with their radius in metres
const BODY: [Bone, Bone, number][] = [
  ["hips", "spine", 0.12],
  ["spine", "chest", 0.108],
  ["chest", "neck", 0.09],
  ["neck", "head", 0.042],
];
for (const side of ["left", "right"] as const)
  BODY.push(
    [`${side}Shoulder`, `${side}UpperArm`, 0.052],
    [`${side}UpperArm`, `${side}LowerArm`, 0.05],
    [`${side}LowerArm`, `${side}Hand`, 0.042],
    [`${side}Hand`, `${side}MiddleDistal`, 0.036],
  );

const HAIR_RADIUS = 0.018; // the strands are wider than the thin chains that move them

// The front of the chest, as spheres from the chest bone: [x, y, z, radius] in metres, measured on the
// DeepSeek-chan model (its own two spheres end about 3 cm inside the surface).
const BUST: [number, number, number, number][] = [
  [-0.064, 0.09, 0.07, 0.087],
  [0.064, 0.09, 0.07, 0.087],
  [0, 0.085, 0.06, 0.096],
];
const SKIN = 0.007; // hair is drawn this far above the surface

const PUSH_OUT = `
#include <skinning_vertex>
for ( int pass = 0; pass < 2; pass ++ ) {
  for ( int i = 0; i < ${BUST.length}; i ++ ) {
    vec3 away = transformed - keepOut[ i ].xyz;
    float far = length( away );
    if ( far < keepOut[ i ].w ) {
      away.z = abs( away.z ); // out to the front, never deeper into the body
      transformed = keepOut[ i ].xyz + away * ( keepOut[ i ].w / max( length( away ), 1e-5 ) );
    }
  }
}
`;

function keepDrawnHairOut(material: THREE.Material, spheres: { value: THREE.Vector4[] }): void {
  const compile = material.onBeforeCompile;
  const key = material.customProgramCacheKey;
  material.onBeforeCompile = (shader, renderer) => {
    compile.call(material, shader, renderer);
    shader.uniforms.keepOut = spheres;
    shader.vertexShader = `uniform vec4 keepOut[ ${BUST.length} ];\n` +
      shader.vertexShader.replace("#include <skinning_vertex>", PUSH_OUT);
  };
  material.customProgramCacheKey = () => `${key.call(material)},keepOut`;
  material.needsUpdate = true;
}

/** Add the colliders and make everything that hangs from the head respect them. Returns what has to be called
 * every frame, after the body has been posed, so that the drawn hair follows the chest. */
export function keepHairOut(vrm: VRM): () => void {
  const springs = vrm.springBoneManager;
  const head = vrm.humanoid.getRawBoneNode("head");
  if (!springs || !head) return () => {};
  vrm.scene.updateMatrixWorld(true);
  const colliders: VRMSpringBoneCollider[] = [];
  for (const [from, to, radius] of BODY) {
    const start = vrm.humanoid.getRawBoneNode(from);
    const end = vrm.humanoid.getRawBoneNode(to);
    if (!start || !end) continue;
    const tail = start.worldToLocal(end.getWorldPosition(new THREE.Vector3()));
    const collider = new VRMSpringBoneCollider(
      new VRMSpringBoneColliderShapeCapsule({ radius, offset: new THREE.Vector3(), tail }));
    start.add(collider);
    collider.updateWorldMatrix(true, false);
    colliders.push(collider);
  }
  const chest = vrm.humanoid.getRawBoneNode("chest");
  // the sphere centres, from the model's upright pose into the chest bone's own coordinates
  const bust = (chest ? BUST : []).map(([x, y, z, radius]) => {
    const centre = chest!.getWorldPosition(new THREE.Vector3()).add(new THREE.Vector3(x, y, z));
    const offset = chest!.worldToLocal(centre);
    const collider = new VRMSpringBoneCollider(new VRMSpringBoneColliderShapeSphere({ radius, offset }));
    chest!.add(collider);
    collider.updateWorldMatrix(true, false);
    colliders.push(collider);
    return { offset, radius };
  });
  const hangsFromHead = (o: THREE.Object3D | null): boolean => o !== null && (o === head || hangsFromHead(o.parent));
  const group = { name: "body", colliders };
  for (const joint of [...springs.joints]) {
    if (!hangsFromHead(joint.bone)) continue;
    // added again so that the manager works out the update order anew
    springs.deleteJoint(joint);
    joint.colliderGroups = [...joint.colliderGroups, group];
    joint.settings.hitRadius = Math.max(joint.settings.hitRadius, HAIR_RADIUS);
    springs.addJoint(joint);
  }
  if (!chest || !bust.length) return () => {};
  const spheres = { value: bust.map(() => new THREE.Vector4()) };
  let hair: THREE.Mesh | null = null;
  const dressed = new Set<THREE.Material>();
  vrm.scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const material of [mesh.material].flat())
      if (/hair/i.test(material.name) && !dressed.has(material)) {
        dressed.add(material);
        keepDrawnHairOut(material, spheres);
        hair = mesh;
      }
  });
  const toHair = new THREE.Matrix4();
  const centre = new THREE.Vector3();
  const follow = () => {
    if (!hair) return;
    chest.updateWorldMatrix(true, false);
    toHair.copy(hair.matrixWorld).invert();
    bust.forEach(({ offset, radius }, i) => {
      centre.copy(offset).applyMatrix4(chest.matrixWorld).applyMatrix4(toHair);
      spheres.value[i].set(centre.x, centre.y, centre.z, radius + SKIN);
    });
  };
  follow();
  return follow;
}
