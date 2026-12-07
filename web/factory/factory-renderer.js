import {
  BoxGeometry, Color, DynamicDrawUsage, InstancedMesh, MeshBasicMaterial,
  Object3D, OrthographicCamera, Scene, Vector3, WebGLRenderer,
} from "https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js";

export function createFactoryRenderer(canvas, backdrop) {
  const context = canvas.getContext("webgl2", { alpha: false, antialias: true });
  if (!context) return null;

  const renderer = new WebGLRenderer({ canvas, context });
  const scene = new Scene();
  scene.background = new Color(backdrop);
  const camera = new OrthographicCamera();
  const geometry = new BoxGeometry();
  const vertexColors = [];
  for (const shade of [.65, .65, 1, .65, .79, .79]) {
    for (let vertex = 0; vertex < 4; vertex++) vertexColors.push(shade, shade, shade);
  }
  geometry.setAttribute("color", geometry.attributes.position.clone());
  geometry.attributes.color.array.set(vertexColors);
  const material = new MeshBasicMaterial({ vertexColors: true });
  const instance = new Object3D();
  const color = new Color();
  const point = new Vector3();
  const layers = new Map();
  let width, height;

  function setBoxes(layer, boxes) {
    let batch = layers.get(layer);
    if (!batch || batch.instanceMatrix.count < boxes.length) {
      if (batch) {
        scene.remove(batch);
        batch.dispose();
      }
      batch = new InstancedMesh(geometry, material, Math.max(1, boxes.length));
      batch.instanceMatrix.setUsage(DynamicDrawUsage);
      batch.frustumCulled = false;
      layers.set(layer, batch);
      scene.add(batch);
    }
    batch.count = boxes.length;
    for (const [index, box] of boxes.entries()) {
      instance.position.set(box.x, box.y, box.z);
      instance.scale.set(box.w, box.h, box.d);
      instance.updateMatrix();
      batch.setMatrixAt(index, instance.matrix);
      batch.setColorAt(index, color.set(box.c));
    }
    batch.instanceMatrix.needsUpdate = true;
    if (batch.instanceColor) batch.instanceColor.needsUpdate = true;
  }

  function resize(nextWidth, nextHeight, density) {
    width = nextWidth;
    height = nextHeight;
    renderer.setPixelRatio(density);
    renderer.setSize(width, height, false);
  }

  function setCamera({ s, c, sp, cp, scale, focusX, focusY, cy, distance, near, far }) {
    camera.position.set(distance * s * cp, distance * sp, distance * c * cp);
    camera.up.set(-s * sp, cp, -c * sp);
    camera.lookAt(0, 0, 0);
    const halfWidth = width / (2 * scale);
    const halfHeight = height / (2 * scale);
    const verticalCenter = focusY + (cy - height / 2) / scale;
    camera.left = focusX - halfWidth;
    camera.right = focusX + halfWidth;
    camera.top = verticalCenter + halfHeight;
    camera.bottom = verticalCenter - halfHeight;
    camera.near = near;
    camera.far = far;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }

  function project([x, y, z]) {
    point.set(x, y, z).project(camera);
    return [(point.x + 1) * width / 2, (1 - point.y) * height / 2];
  }

  return { setBoxes, resize, setCamera, project, render: () => renderer.render(scene, camera) };
}
