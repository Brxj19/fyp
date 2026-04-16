import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const threeStage = document.getElementById("threeStage");
const canvas = document.getElementById("poseCanvas");
const context = canvas.getContext("2d");

const statusNode = document.getElementById("avatarStatus");
const glossNode = document.getElementById("currentGloss");
const viewerModelTitle = document.getElementById("viewerModelTitle");
const assetSourceLabel = document.getElementById("assetSourceLabel");

const avatarScaleInput = document.getElementById("avatarScale");
const avatarScaleValue = document.getElementById("avatarScaleValue");
const exposureRange = document.getElementById("exposureRange");
const exposureValue = document.getElementById("exposureValue");
const backgroundPreset = document.getElementById("backgroundPreset");
const autoRotateToggle = document.getElementById("autoRotateToggle");
const wireframeToggle = document.getElementById("wireframeToggle");
const gridToggle = document.getElementById("gridToggle");

const fitViewButton = document.getElementById("fitViewButton");
const resetViewButton = document.getElementById("resetViewButton");
const loadDefaultAssetButton = document.getElementById("loadDefaultAssetButton");
const playPoseButton = document.getElementById("playPoseButton");
const glbUploadInput = document.getElementById("glbUploadInput");

const metricMeshes = document.getElementById("metricMeshes");
const metricMaterials = document.getElementById("metricMaterials");
const metricVertices = document.getElementById("metricVertices");
const metricAnimations = document.getElementById("metricAnimations");

const inspectorModelName = document.getElementById("inspectorModelName");
const inspectorBounds = document.getElementById("inspectorBounds");
const inspectorAnimations = document.getElementById("inspectorAnimations");

const POSE_CONNECTIONS = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const BACKGROUNDS = {
  studio: { scene: "#c8b99d", css: "linear-gradient(180deg, #cdbb9e 0%, #c8b99d 100%)" },
  slate: { scene: "#7b8587", css: "linear-gradient(180deg, #8b9798 0%, #6f7a7c 100%)" },
  mint: { scene: "#b5c8bf", css: "linear-gradient(180deg, #c6d7ce 0%, #a7bbb2 100%)" },
  paper: { scene: "#dfd8c9", css: "linear-gradient(180deg, #ece5d8 0%, #d8cebb 100%)" },
};

let playback = null;
let playbackAnimationId = null;
let sceneState = null;
let currentAssetUrl = "/assets/ybot.glb";
let uploadedObjectUrl = null;
let lastSignsPayload = [];
let rigState = null;

function getAvatarScale() {
  return Number.parseFloat(avatarScaleInput.value);
}

function setStatus(message) {
  statusNode.textContent = message;
}

function setModelTitle(title) {
  viewerModelTitle.textContent = title;
  inspectorModelName.textContent = title;
}

function getPointFromFrame(frame, index, offset = 0) {
  const base = offset + index * 3;
  return new THREE.Vector3(frame[base], frame[base + 1], frame[base + 2]);
}

function averageVectors(vectors) {
  const result = new THREE.Vector3();
  for (const vector of vectors) {
    result.add(vector);
  }
  return result.multiplyScalar(1 / vectors.length);
}

function updateAvatarScaleLabel() {
  avatarScaleValue.textContent = `${getAvatarScale().toFixed(2)}x`;
}

function updateExposureLabel() {
  exposureValue.textContent = Number.parseFloat(exposureRange.value).toFixed(2);
}

function initThreeStage() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BACKGROUNDS.studio.scene);

  const camera = new THREE.PerspectiveCamera(52, 1, 0.05, 200);
  camera.position.set(0, 0, 12);
  camera.lookAt(0, 0, 0);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = Number.parseFloat(exposureRange.value);
  threeStage.appendChild(renderer.domElement);
  threeStage.style.background = BACKGROUNDS.studio.css;

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.autoRotate = false;
  controls.autoRotateSpeed = 1.6;
  controls.target.set(0, 0, 0);
  controls.minDistance = 0.5;
  controls.maxDistance = 60;
  controls.enablePan = true;
  controls.panSpeed = 1.2;
  controls.rotateSpeed = 0.8;
  controls.zoomSpeed = 1.2;
  controls.screenSpacePanning = true;
  controls.update();

  const hemi = new THREE.HemisphereLight("#fff4e2", "#8c7258", 1.8);
  const keyLight = new THREE.DirectionalLight("#ffffff", 2.2);
  keyLight.position.set(5, 8, 5);
  const fillLight = new THREE.DirectionalLight("#ffd7bf", 1.1);
  fillLight.position.set(-4, 3, 2);
  const rimLight = new THREE.DirectionalLight("#dce8f4", 0.7);
  rimLight.position.set(0, 4, -5);

  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(4.8, 96),
    new THREE.MeshStandardMaterial({ color: "#bba88b", roughness: 0.98, metalness: 0.0 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.7;

  const grid = new THREE.GridHelper(12, 24, "#5c6467", "#9fa8a5");
  grid.position.y = -1.69;

  const avatarGroup = new THREE.Group();
  const debugMaterial = new THREE.MeshStandardMaterial({ color: "#b25330" });
  const debugMesh = new THREE.Mesh(new THREE.SphereGeometry(0.07, 18, 18), debugMaterial);
  debugMesh.visible = false;

  scene.add(hemi, keyLight, fillLight, rimLight, floor, grid, avatarGroup, debugMesh);

  sceneState = {
    scene,
    camera,
    renderer,
    controls,
    avatarGroup,
    avatarRoot: null,
    mixer: null,
    clock: new THREE.Clock(),
    floor,
    grid,
    debugMesh,
    fitCenter: new THREE.Vector3(0, 0, 0),
    fitDistance: 7.5,
    fitRadius: 1.8,
    modelName: "No model loaded",
    currentPoseFrame: null,
  };

  const resizeObserver = new ResizeObserver(() => {
    const w = Math.max(threeStage.clientWidth, 1);
    const h = Math.max(threeStage.clientHeight, 1);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  });
  resizeObserver.observe(threeStage);

  function animate(timestamp) {
    const delta = sceneState.clock.getDelta();
    if (sceneState.mixer) sceneState.mixer.update(delta);
    updateAvatarPreview(timestamp);
    sceneState.controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }

  requestAnimationFrame(animate);
}

function releaseUploadedObjectUrl() {
  if (uploadedObjectUrl) {
    URL.revokeObjectURL(uploadedObjectUrl);
    uploadedObjectUrl = null;
  }
}

function applyBackgroundPreset(name) {
  const preset = BACKGROUNDS[name] || BACKGROUNDS.studio;
  if (!sceneState) {
    return;
  }
  sceneState.scene.background = new THREE.Color(preset.scene);
  threeStage.style.background = preset.css;
}

function fitCameraToObject(object, fitOffset = 1.6) {
  if (!sceneState || !object) return;

  const width = Math.max(threeStage.clientWidth, 1);
  const height = Math.max(threeStage.clientHeight, 1);
  sceneState.renderer.setSize(width, height, false);
  sceneState.camera.aspect = width / height;
  sceneState.camera.updateProjectionMatrix();

  const box = new THREE.Box3().setFromObject(object);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());

  const sphere = new THREE.Sphere();
  box.getBoundingSphere(sphere);
  const radius = sphere.radius;

  const fovRad = (sceneState.camera.fov * Math.PI) / 180;
  const fovH = 2 * Math.atan(Math.tan(fovRad / 2) * sceneState.camera.aspect);
  const distByHeight = radius / Math.sin(fovRad / 2);
  const distByWidth = radius / Math.sin(fovH / 2);
  const distance = fitOffset * Math.max(distByHeight, distByWidth);

  const direction = new THREE.Vector3(0, 0.05, 1).normalize();
  const orbitCenter = new THREE.Vector3(0, center.y, 0);
  sceneState.camera.position.copy(orbitCenter.clone().add(direction.multiplyScalar(distance)));
  sceneState.controls.target.copy(orbitCenter);
  sceneState.controls.update();

  sceneState.fitCenter.copy(orbitCenter);
  sceneState.fitDistance = distance;
  sceneState.fitRadius = radius;

  inspectorBounds.textContent =
    `${size.x.toFixed(2)} × ${size.y.toFixed(2)} × ${size.z.toFixed(2)}`;
}

function findFirstChildBone(bone) {
  return bone.children.find((child) => child.isBone) || null;
}

function buildRigState(root) {
  const boneMap = new Map();
  root.traverse((node) => {
    if (node.isBone) {
      boneMap.set(node.name, node);
    }
  });

  const names = {
    spine: "mixamorig_Spine",
    spine1: "mixamorig_Spine1",
    spine2: "mixamorig_Spine2",
    neck: "mixamorig_Neck",
    leftShoulder: "mixamorig_LeftShoulder",
    leftArm: "mixamorig_LeftArm",
    leftForeArm: "mixamorig_LeftForeArm",
    leftHand: "mixamorig_LeftHand",
    rightShoulder: "mixamorig_RightShoulder",
    rightArm: "mixamorig_RightArm",
    rightForeArm: "mixamorig_RightForeArm",
    rightHand: "mixamorig_RightHand",
  };

  const bones = {};
  for (const [key, name] of Object.entries(names)) {
    bones[key] = boneMap.get(name) || null;
  }

  const rest = {};
  for (const [key, bone] of Object.entries(bones)) {
    if (!bone) continue;
    const child = findFirstChildBone(bone);
    rest[key] = {
      localQuaternion: bone.quaternion.clone(),
      childDirectionLocal: child ? child.position.clone().normalize() : new THREE.Vector3(0, 1, 0),
    };
  }

  return { bones, rest };
}

function resetRigToRestPose() {
  if (!rigState) return;
  for (const [key, bone] of Object.entries(rigState.bones)) {
    if (!bone || !rigState.rest[key]) continue;
    bone.quaternion.copy(rigState.rest[key].localQuaternion);
  }
}

function applyBoneDirection(boneKey, targetDirectionWorld, smoothing = 0.22) {
  if (!rigState) return;
  const bone = rigState.bones[boneKey];
  const rest = rigState.rest[boneKey];
  if (!bone || !rest || targetDirectionWorld.lengthSq() < 1e-6) return;

  const parentWorldQuaternion = new THREE.Quaternion();
  if (bone.parent?.isBone) {
    bone.parent.getWorldQuaternion(parentWorldQuaternion);
  } else {
    parentWorldQuaternion.identity();
  }

  const targetDirParent = targetDirectionWorld.clone().normalize().applyQuaternion(parentWorldQuaternion.clone().invert());
  const restDirParent = rest.childDirectionLocal.clone().applyQuaternion(rest.localQuaternion).normalize();

  if (targetDirParent.lengthSq() < 1e-6 || restDirParent.lengthSq() < 1e-6) return;

  const delta = new THREE.Quaternion().setFromUnitVectors(restDirParent, targetDirParent);
  const desired = delta.multiply(rest.localQuaternion.clone());
  bone.quaternion.slerp(desired, smoothing);
}

function restoreCameraView() {
  if (!sceneState) {
    return;
  }
  const direction = new THREE.Vector3(0, 0.05, 1).normalize();
  const position = sceneState.fitCenter.clone().add(direction.multiplyScalar(sceneState.fitDistance));
  sceneState.camera.position.copy(position);
  sceneState.controls.target.copy(sceneState.fitCenter);
  sceneState.controls.update();
}

function setWireframe(enabled) {
  if (!sceneState?.avatarRoot) {
    return;
  }
  sceneState.avatarRoot.traverse((node) => {
    if (node.isMesh && node.material) {
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const material of materials) {
        material.wireframe = enabled;
      }
    }
  });
}

function collectSceneStats(root, animations) {
  const materials = new Set();
  let meshes = 0;
  let vertices = 0;

  root.traverse((node) => {
    if (!node.isMesh) {
      return;
    }
    meshes += 1;
    if (node.geometry?.attributes?.position) {
      vertices += node.geometry.attributes.position.count;
    }
    const localMaterials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of localMaterials) {
      if (material) {
        materials.add(material.uuid);
      }
    }
  });

  metricMeshes.textContent = String(meshes);
  metricMaterials.textContent = String(materials.size);
  metricVertices.textContent = vertices.toLocaleString();
  metricAnimations.textContent = String(animations.length);
  inspectorAnimations.textContent = animations.length
    ? animations.map((clip) => `${clip.name || "Unnamed Clip"} (${clip.duration.toFixed(2)}s)`).join("\n")
    : "No clips";
}

function centerObjectAtOrigin(object) {
  object.updateWorldMatrix(true, true);
  const box = new THREE.Box3().setFromObject(object);
  const center = box.getCenter(new THREE.Vector3());
  const minY = box.min.y;
  object.position.x -= center.x;
  object.position.y -= minY + 1.7;
  object.position.z -= center.z;
  object.updateWorldMatrix(true, true);
}

function applyAvatarScale() {
  if (!sceneState?.avatarRoot) {
    return;
  }
  sceneState.avatarRoot.scale.setScalar(getAvatarScale());
  fitCameraToObject(sceneState.avatarRoot, 1.35);
}

function clearModel() {
  if (!sceneState) {
    return;
  }
  sceneState.avatarGroup.clear();
  sceneState.avatarRoot = null;
  sceneState.mixer = null;
  sceneState.debugMesh.visible = false;
  metricMeshes.textContent = "0";
  metricMaterials.textContent = "0";
  metricVertices.textContent = "0";
  metricAnimations.textContent = "0";
  inspectorBounds.textContent = "-";
  inspectorAnimations.textContent = "No clips";
  rigState = null;
}

function loadGltfFromUrl(url, label) {
  if (!sceneState) {
    return;
  }

  setStatus(`Loading ${label} ...`);
  const loader = new GLTFLoader();
  loader.load(
    url,
    (gltf) => {
      clearModel();
      sceneState.avatarGroup.add(gltf.scene);
      gltf.scene.position.set(0, -1.7, 0);
      gltf.scene.rotation.y = Math.PI;
      gltf.scene.scale.setScalar(getAvatarScale());
      centerObjectAtOrigin(gltf.scene);

      sceneState.avatarRoot = gltf.scene;
      rigState = buildRigState(gltf.scene);
      sceneState.modelName = label;
      setModelTitle(label);
      assetSourceLabel.textContent = `Source: ${label}`;

      if (gltf.animations?.length) {
        sceneState.mixer = new THREE.AnimationMixer(gltf.scene);
        const action = sceneState.mixer.clipAction(gltf.animations[0]);
        action.play();
      }

      collectSceneStats(gltf.scene, gltf.animations || []);
      fitCameraToObject(gltf.scene, 1.35);
      setWireframe(wireframeToggle.checked);
      setStatus("Model loaded. Orbit, zoom, and pan are active.");
    },
    undefined,
    () => {
      clearModel();
      setModelTitle("No model loaded");
      assetSourceLabel.textContent = `Source: ${label}`;
      setStatus("Unable to load GLB asset. Check the file path or upload a local model.");
    }
  );
}

function loadDefaultAsset() {
  releaseUploadedObjectUrl();
  currentAssetUrl = "/assets/ybot.glb";
  loadGltfFromUrl(currentAssetUrl, "ybot.glb");
}

function loadUploadedFile(file) {
  if (!file) {
    return;
  }
  releaseUploadedObjectUrl();
  uploadedObjectUrl = URL.createObjectURL(file);
  currentAssetUrl = uploadedObjectUrl;
  loadGltfFromUrl(currentAssetUrl, file.name);
}

function extractPoseAnchors(frame) {
  const getPoint = (index) => ({
    x: frame[index * 3],
    y: frame[index * 3 + 1],
    z: frame[index * 3 + 2],
  });
  return {
    leftWrist: getPoint(15),
    rightWrist: getPoint(16),
    leftShoulder: getPoint(11),
    rightShoulder: getPoint(12),
  };
}

function updateAvatarPreview(timestamp) {
  if (!sceneState) {
    return;
  }

  const frame = sceneState.currentPoseFrame;
  if (!frame) {
    sceneState.debugMesh.visible = false;
    resetRigToRestPose();
    return;
  }

  const anchors = extractPoseAnchors(frame);
  sceneState.debugMesh.visible = true;
  sceneState.debugMesh.position.set(
    (anchors.rightWrist.x - anchors.leftWrist.x) * 0.75,
    0.55 + (anchors.leftShoulder.y + anchors.rightShoulder.y) * -0.35,
    (anchors.rightWrist.z + anchors.leftWrist.z) * 0.25
  );

  if (sceneState.avatarRoot && rigState) {
    const leftShoulder = getPointFromFrame(frame, 11);
    const rightShoulder = getPointFromFrame(frame, 12);
    const leftElbow = getPointFromFrame(frame, 13);
    const rightElbow = getPointFromFrame(frame, 14);
    const leftWrist = getPointFromFrame(frame, 15);
    const rightWrist = getPointFromFrame(frame, 16);
    const leftHip = getPointFromFrame(frame, 23);
    const rightHip = getPointFromFrame(frame, 24);

    const leftHandBase = 99;
    const rightHandBase = 162;
    const leftPalm = averageVectors([
      getPointFromFrame(frame, 5, leftHandBase),
      getPointFromFrame(frame, 9, leftHandBase),
      getPointFromFrame(frame, 13, leftHandBase),
      getPointFromFrame(frame, 17, leftHandBase),
    ]);
    const rightPalm = averageVectors([
      getPointFromFrame(frame, 5, rightHandBase),
      getPointFromFrame(frame, 9, rightHandBase),
      getPointFromFrame(frame, 13, rightHandBase),
      getPointFromFrame(frame, 17, rightHandBase),
    ]);

    const shoulderCenter = averageVectors([leftShoulder, rightShoulder]);
    const hipCenter = averageVectors([leftHip, rightHip]);

    applyBoneDirection("spine", shoulderCenter.clone().sub(hipCenter), 0.18);
    applyBoneDirection("spine1", shoulderCenter.clone().sub(hipCenter), 0.16);
    applyBoneDirection("spine2", shoulderCenter.clone().sub(hipCenter), 0.14);
    applyBoneDirection("neck", shoulderCenter.clone().sub(hipCenter).add(new THREE.Vector3(0, 0.5, 0)), 0.12);

    applyBoneDirection("leftShoulder", leftElbow.clone().sub(leftShoulder), 0.22);
    applyBoneDirection("leftArm", leftElbow.clone().sub(leftShoulder), 0.26);
    applyBoneDirection("leftForeArm", leftWrist.clone().sub(leftElbow), 0.28);
    applyBoneDirection("leftHand", leftPalm.clone().sub(leftWrist), 0.24);

    applyBoneDirection("rightShoulder", rightElbow.clone().sub(rightShoulder), 0.22);
    applyBoneDirection("rightArm", rightElbow.clone().sub(rightShoulder), 0.26);
    applyBoneDirection("rightForeArm", rightWrist.clone().sub(rightElbow), 0.28);
    applyBoneDirection("rightHand", rightPalm.clone().sub(rightWrist), 0.24);

    sceneState.avatarRoot.rotation.y = Math.PI;
    sceneState.avatarRoot.scale.setScalar(getAvatarScale());
  }
}

function resizeCanvasForDisplay() {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(Math.floor(rect.width * ratio), 1);
  const height = Math.max(Math.floor(rect.height * ratio), 1);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function clearCanvas() {
  resizeCanvasForDisplay();
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#f1e7cf";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "rgba(178, 83, 48, 0.08)";
  for (let index = 0; index < 14; index += 1) {
    context.beginPath();
    context.arc((canvas.width / 14) * index, canvas.height * 0.22, canvas.width * 0.025, 0, Math.PI * 2);
    context.fill();
  }
}

function chunkFrame(frame, offset, count) {
  const points = [];
  for (let index = 0; index < count; index += 1) {
    const base = offset + index * 3;
    points.push({
      x: frame[base],
      y: frame[base + 1],
      z: frame[base + 2],
    });
  }
  return points;
}

function projectPoints(points, viewport) {
  const valid = points.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  if (!valid.length) {
    return points.map(() => null);
  }

  const xs = valid.map((point) => point.x);
  const ys = valid.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(maxX - minX, 1e-3);
  const spanY = Math.max(maxY - minY, 1e-3);
  const scale = Math.min(viewport.width / spanX, viewport.height / spanY) * 0.82;
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;

  return points.map((point) => {
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) {
      return null;
    }
    return {
      x: viewport.centerX + (point.x - centerX) * scale,
      y: viewport.centerY + (point.y - centerY) * scale * -1,
      z: point.z,
    };
  });
}

function drawConnections(points, connections, color, width) {
  context.strokeStyle = color;
  context.lineWidth = width;
  context.lineCap = "round";
  for (const [start, end] of connections) {
    if (!points[start] || !points[end]) {
      continue;
    }
    context.beginPath();
    context.moveTo(points[start].x, points[start].y);
    context.lineTo(points[end].x, points[end].y);
    context.stroke();
  }
}

function drawPoints(points, color, radius) {
  context.fillStyle = color;
  for (const point of points) {
    if (!point) {
      continue;
    }
    context.beginPath();
    context.arc(point.x, point.y, radius, 0, Math.PI * 2);
    context.fill();
  }
}

function drawFrame(frame) {
  clearCanvas();

  const pose = chunkFrame(frame, 0, 33);
  const leftHand = chunkFrame(frame, 99, 21);
  const rightHand = chunkFrame(frame, 162, 21);

  const viewport = {
    width: canvas.width * 0.62,
    height: canvas.height * 0.76,
    centerX: canvas.width * 0.5,
    centerY: canvas.height * 0.56,
  };

  const projectedPose = projectPoints(pose, viewport);
  const projectedLeftHand = projectPoints(leftHand, viewport);
  const projectedRightHand = projectPoints(rightHand, viewport);

  drawConnections(projectedPose, POSE_CONNECTIONS, "#223138", 5);
  drawConnections(projectedLeftHand, HAND_CONNECTIONS, "#b25330", 3);
  drawConnections(projectedRightHand, HAND_CONNECTIONS, "#2a6b66", 3);

  drawPoints(projectedPose, "#162126", 5);
  drawPoints(projectedLeftHand, "#b25330", 4);
  drawPoints(projectedRightHand, "#2a6b66", 4);
}

function flattenSigns(signs) {
  const frames = [];
  for (const sign of signs) {
    for (const frame of sign.keypoints || []) {
      frames.push({ gloss: sign.gloss, frame });
    }
    for (let gap = 0; gap < 5; gap += 1) {
      const lastFrame = sign.keypoints?.[sign.keypoints.length - 1];
      if (lastFrame) {
        frames.push({ gloss: sign.gloss, frame: lastFrame });
      }
    }
  }
  return frames;
}

function stopPlayback() {
  if (playbackAnimationId !== null) {
    cancelAnimationFrame(playbackAnimationId);
    playbackAnimationId = null;
  }
  playback = null;
}

function playSigns(signs) {
  stopPlayback();
  lastSignsPayload = signs;

  if (!signs.length) {
    clearCanvas();
    glossNode.textContent = "No gloss";
    setStatus("No glosses matched the current vocabulary.");
    if (sceneState) {
      sceneState.currentPoseFrame = null;
    }
    return;
  }

  const sequence = flattenSigns(signs);
  const labels = signs.map((sign) => sign.gloss).join(" -> ");
  setStatus(`Pose preview active for: ${labels}`);

  playback = {
    frames: sequence,
    frameIndex: 0,
    frameDurationMs: 1000 / 18,
    lastTimestamp: 0,
  };

  function tick(timestamp) {
    if (!playback) {
      return;
    }
    if (!playback.lastTimestamp || timestamp - playback.lastTimestamp >= playback.frameDurationMs) {
      const current = playback.frames[playback.frameIndex];
      drawFrame(current.frame);
      glossNode.textContent = current.gloss;
      if (sceneState) {
        sceneState.currentPoseFrame = current.frame;
      }
      playback.frameIndex = (playback.frameIndex + 1) % playback.frames.length;
      playback.lastTimestamp = timestamp;
    }
    playbackAnimationId = requestAnimationFrame(tick);
  }

  playbackAnimationId = requestAnimationFrame(tick);
}

window.addEventListener("resize", () => {
  clearCanvas();
});

window.addEventListener("sign-data", (event) => {
  const signs = event.detail?.signs || [];
  playSigns(signs);
});

avatarScaleInput.addEventListener("input", () => {
  updateAvatarScaleLabel();
  applyAvatarScale();
});

exposureRange.addEventListener("input", () => {
  updateExposureLabel();
  if (sceneState) {
    sceneState.renderer.toneMappingExposure = Number.parseFloat(exposureRange.value);
  }
});

backgroundPreset.addEventListener("change", () => {
  applyBackgroundPreset(backgroundPreset.value);
});

autoRotateToggle.addEventListener("change", () => {
  if (sceneState) {
    sceneState.controls.autoRotate = autoRotateToggle.checked;
  }
});

wireframeToggle.addEventListener("change", () => {
  setWireframe(wireframeToggle.checked);
});

gridToggle.addEventListener("change", () => {
  if (sceneState) {
    sceneState.grid.visible = gridToggle.checked;
  }
});

fitViewButton.addEventListener("click", () => {
  if (sceneState?.avatarRoot) {
    fitCameraToObject(sceneState.avatarRoot, 1.35);
  }
});

resetViewButton.addEventListener("click", () => {
  restoreCameraView();
});

loadDefaultAssetButton.addEventListener("click", () => {
  loadDefaultAsset();
});

glbUploadInput.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  loadUploadedFile(file);
});

playPoseButton.addEventListener("click", () => {
  if (lastSignsPayload.length) {
    playSigns(lastSignsPayload);
  }
});

updateAvatarScaleLabel();
updateExposureLabel();
clearCanvas();
initThreeStage();
applyBackgroundPreset(backgroundPreset.value);
loadDefaultAsset();
