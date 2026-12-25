// Copyright 2026 The PixRenderer Authors.
// SPDX-License-Identifier: Apache-2.0

// Stand-ins for a character: four builds, four motions and two cameras, 121 frames each.
// All lengths are in body heights. `drawFigure` also returns the joints of the figure, as the camera sees them.
import * as THREE from './three.module.js';

const WIDTH = 1280, HEIGHT = 704, FRAMES = 121, TAU = 2 * Math.PI;
const { sin, cos, max, min, sqrt, floor, PI } = Math;

// Heights of the joints when standing, sizes of the parts, and radii of the limbs
const BUILDS = {
  block: { hip: .389, shoulder: .657, head: .275, shoulders: .343, pelvis: .184, arm: .286, limb: .057, foot: .053 },
  round: { hip: .337, shoulder: .596, head: .343, shoulders: .319, pelvis: .172, arm: .265, limb: .061, foot: .054 },
  stick: { hip: .539, shoulder: .837, head: .109, shoulders: .162, pelvis: .101, arm: .358, limb: .016, foot: .035 },
  doll: { hip: .525, shoulder: .815, head: .126, shoulders: .189, pelvis: .104, arm: .352, limb: .032, foot: .036 },
};
const GAITS = {
  walk: { strides: 4, reach: .51, swing: .5, raise: .23, bounce: .022, lean: .014, tilt: .026, arms: .61, shoulder: .18, elbow: .36 },
  run: { strides: 6, reach: .69, swing: .635, raise: .37, bounce: .07, lean: .051, tilt: .17, arms: .94, shoulder: .48, elbow: .99 },
};

// Scene

const canvas = document.createElement('canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setSize(WIDTH, HEIGHT, false);
const scene = new THREE.Scene(), aspect = WIDTH / HEIGHT;
const camera = new THREE.OrthographicCamera(-aspect / 2, aspect / 2, .5, -.5, .01, 40);
const sun = new THREE.DirectionalLight(0xffffff, 2.15);
sun.position.set(-.42, 1.2, 2.2);
scene.add(sun, new THREE.AmbientLight(0xffffff, .59));

const BOX = new THREE.BoxGeometry(1, 1, 1), BALL = new THREE.SphereGeometry(.5, 28, 20);
const ROD = new THREE.CylinderGeometry(.5, .5, 1, 24);
const UP = new THREE.Vector3(0, 1, 0);
const vec = (x, y, z) => new THREE.Vector3(x, y, z);
const greys = new Map(), meshes = [];
let used = 0; // meshes are reused from frame to frame

function solid(geometry, position, [x, y, z], grey, turn = 0) {
  if (!greys.has(grey)) greys.set(grey, new THREE.MeshLambertMaterial({ color: grey * 0x010101 }));
  if (used === meshes.length) {
    meshes.push(new THREE.Mesh());
    scene.add(meshes[used]);
  }
  const mesh = meshes[used++];
  Object.assign(mesh, { visible: true, geometry, material: greys.get(grey) });
  mesh.position.copy(position);
  mesh.scale.set(x, y, z);
  mesh.rotation.set(0, turn, 0);
  return mesh;
}

function rod(from, to, radius, square, turn) {
  const axis = to.clone().sub(from), length = axis.length();
  const mesh = solid(square ? BOX : ROD, from.clone().lerp(to, .5), [2 * radius, length + .003, 2 * radius], 222);
  const twist = new THREE.Quaternion().setFromAxisAngle(UP, turn);
  mesh.quaternion.setFromUnitVectors(UP, axis.normalize()).multiply(twist);
}

// A paved square with a railing and two kiosks, so that camera motion is visible
function drawGround() {
  solid(BOX, vec(0, -.03, 1), [22, .06, 24], 103);
  for (let i = -6; i <= 6; i++) solid(BOX, vec(i * .81, .002, 0), [.009, .002, 13], 77);
  for (let i = -4; i <= 12; i++) solid(BOX, vec(0, .002, i * .74), [13, .002, .009], 75);
  for (let i = -7; i <= 7; i++) solid(BOX, vec(i * .54, .201, -1.55), [.034, .405, .034], 143);
  for (const y of [.11, .4]) solid(BOX, vec(0, y, -1.55), [8, .035, .036], 155);
  for (const side of [-1, 1]) {
    solid(BOX, vec(1.31 * side, .42, -3), [1.03, .84, .38], 99);
    solid(BOX, vec(1.31 * side, .85, -3), [1.085, .048, .45], 135);
    for (let i = 0; i < 3; i++) solid(BOX, vec((.94 + .29 * i) * side, .61, -2.8), [.16, .24, .03], 60);
  }
}

// Motion

const ease = x => { x = min(1, max(0, x)); return x * x * (3 - 2 * x); };

function drawFigure(build, motion, following, frame) {
  const body = BUILDS[build], gait = GAITS[motion];
  if (!body || !(gait || motion === 'pivot' || motion === 'jump') || !(frame >= 0 && frame < FRAMES)) {
    throw Error(`no frame ${frame} of ${build} ${motion}`);
  }
  used = 0;
  drawGround();
  const square = build === 'block', thin = build === 'stick', wide = build === 'round';
  const part = square ? BOX : BALL;

  const time = frame / (FRAMES - 1), phase = ease((time - .018) / .964);
  const strides = gait ? gait.strides : GAITS.walk.strides, cycle = phase * strides;
  const step = (body.hip - body.foot) * (gait ?? GAITS.walk).reach;
  const heading = q => .4 * sin(TAU * q / strides);
  const angle = gait ? heading(cycle) : motion === 'pivot' ? TAU * phase : 0;
  const front = vec(sin(angle), 0, cos(angle)), right = vec(cos(angle), 0, -sin(angle));
  const hop = motion === 'jump' ? sin(2 * TAU * phase) : 0;
  const lift = max(0, hop) ** 1.2, crouch = .19 * max(0, -hop);
  const amount = ease(2 * cycle) * ease(2 * (strides - cycle)); // of the gait, which starts and ends at rest

  // Where the body is on the ground after q strides
  function path(q) {
    const u = TAU * q / strides;
    if (gait) return vec(.8 * strides * step * (1 - cos(u)) / TAU, 0, 2 * step * q);
    if (motion === 'pivot') return vec(.155 * sin(u), 0, .08 * (1 - cos(u)));
    return vec(.145 * (1 - cos(u)), 0, .12 * q / strides);
  }
  const base = path(cycle);

  // Feet. While a foot carries weight it stays where it is on the ground.
  const feet = [1, -1].map(side => {
    let foot = base.clone().addScaledVector(right, body.pelvis * side * .55);
    foot.y = body.foot;
    if (gait) {
      const print = q => {
        q = min(strides, max(0, q));
        return path(q).addScaledVector(vec(cos(heading(q)), 0, -sin(heading(q))), body.pelvis * side * .53);
      };
      const shift = side > 0 ? 0 : .5, stance = (1 - gait.swing) / 2;
      const last = floor(cycle + shift + stance) - shift;
      const u = min(1, max(0, (cycle - last - stance) / gait.swing));
      foot = print(last).lerp(print(last + 1), ease(u));
      foot.y = body.foot + amount * gait.raise * (body.hip - body.foot) * sin(PI * u) ** 2;
    }
    if (motion === 'pivot') foot.y += .048 * max(0, side * sin(4 * TAU * phase));
    if (motion === 'jump') foot.y += (.16 + side * .012) * lift;
    return foot;
  });

  // Hips, as high as both legs allow
  const leg = body.hip - body.foot;
  const hips = base.clone().addScaledVector(right, gait ? .019 * amount * sin(TAU * cycle) : 0);
  hips.y = body.hip - leg * (.024 + crouch) + .093 * lift - (gait ? gait.bounce * amount * cos(2 * TAU * cycle) : 0);
  feet.forEach((foot, i) => {
    const hip = hips.clone().addScaledVector(right, (i ? -1 : 1) * body.pelvis / 2);
    hip.y = foot.y;
    hips.y = min(hips.y, foot.y + .998 * sqrt(max(0, leg * leg - hip.distanceToSquared(foot))));
  });
  const neck = hips.clone().addScaledVector(UP, body.shoulder - body.hip)
    .addScaledVector(front, (gait ?? GAITS.walk).lean * amount + crouch * .19);
  const head = neck.clone().addScaledVector(UP, 1 - body.shoulder - body.head / 2);
  const joints = {
    pelvis: hips, neck, head,
    top: head.clone().addScaledVector(UP, body.head / 2), chin: head.clone().addScaledVector(UP, -body.head / 2),
    nose: head.clone().addScaledVector(front, .427 * body.head),
  };

  // Trunk and head
  if (thin) {
    rod(hips, neck, .024, false, angle);
    for (const [centre, span] of [[hips, body.pelvis], [neck, body.shoulders]]) {
      rod(centre.clone().addScaledVector(right, -span / 2), centre.clone().addScaledVector(right, span / 2), .018, false, angle);
    }
  } else {
    const height = (body.shoulder - body.hip) * (square ? 1 : 1.44), span = body.shoulders;
    solid(part, hips.clone().lerp(neck, .5), [span * (wide ? 1.15 : .96), height, span * (wide ? .96 : .66)], 215, angle)
      .rotateX((gait ?? GAITS.walk).tilt * amount);
    solid(part, hips, [span * .91, .116, span * .61], 183, angle);
  }
  rod(neck, head, body.head * .215, false, angle);
  solid(part, head, [body.head * (square ? 1.09 : .93), body.head, body.head * .94], 252, angle);
  if (!thin) {
    const nose = head.clone().addScaledVector(front, .467 * body.head);
    solid(BALL, nose, [body.head * .148, body.head * .166, body.head * .16], 210);
  }

  // Legs and arms
  const spread = .148 + .99 * lift + (motion === 'pivot' ? .52 * (1 - cos(TAU * phase)) : 0);
  feet.forEach((ankle, i) => {
    const side = i ? -1 : 1, name = i ? 'right' : 'left';
    const hip = hips.clone().addScaledVector(right, side * body.pelvis / 2);
    const axis = ankle.clone().sub(hip), half = axis.length() / 2;
    axis.normalize();
    const bend = front.clone().addScaledVector(axis, -axis.dot(front)).normalize();
    const knee = hip.clone().lerp(ankle, .5).addScaledVector(bend, sqrt(max(0, (leg / 2) ** 2 - half ** 2)));

    const shoulder = neck.clone().addScaledVector(right, side * body.shoulders / 2);
    const swing = gait ? side * gait.arms * amount * sin(TAU * cycle) : 0;
    const along = (from, tilt, length) => from.clone().addScaledVector(front, sin(tilt) * length * cos(spread))
      .addScaledVector(UP, -cos(tilt) * length * cos(spread)).addScaledVector(right, side * sin(spread) * length);
    const { shoulder: back, elbow: fold } = gait ?? GAITS.walk;
    const elbow = along(shoulder, -swing - back * amount, body.arm * .52);
    const wrist = along(elbow, -swing + fold * amount, body.arm * .48);

    Object.entries({ hip, knee, ankle, shoulder, elbow, wrist }).forEach(([k, v]) => { joints[`${name}_${k}`] = v; });
    for (const [from, to, size] of [[hip, knee, 1], [knee, ankle, .89], [shoulder, elbow, .84], [elbow, wrist, .75]]) {
      rod(from, to, body.limb * size, square, angle);
    }
    for (const joint of [shoulder, elbow, knee, wrist]) solid(part, joint, Array(3).fill(2 * body.limb), 198, angle);
    const shoe = ankle.clone().addScaledVector(front, body.foot * .48);
    solid(part, shoe, [body.foot * 1.9, body.foot * 2, body.foot * 3.1], 169, angle);
  });
  for (let i = used; i < meshes.length; i++) meshes[i].visible = false;

  // Camera
  const follow = following ? .82 : 0, target = vec(follow * base.x, .482, follow * base.z);
  camera.position.copy(target).add(vec(following ? .83 * sin(TAU * time) : 0, .134, 7.5));
  camera.lookAt(target);
  camera.zoom = (motion === 'jump' ? .793 : .84) * (following ? 1 - .054 * (1 - cos(TAU * time)) : 1);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const xy = Object.fromEntries(Object.entries(joints).map(([name, position]) => {
    const p = position.clone().project(camera);
    return [name, [WIDTH / 2 * (1 + p.x), HEIGHT / 2 * (1 - p.y)].map(v => +v.toFixed(3))];
  }));
  return { xy, angle, azimuth: Math.atan2(camera.position.x - target.x, 7.5), zoom: camera.zoom };
}

window.drawFigure = (...args) => {
  const joints = drawFigure(...args);
  renderer.render(scene, camera);
  return joints;
};
window.joints = drawFigure;
window.picture = () => canvas.toDataURL('image/png').split(',')[1];
