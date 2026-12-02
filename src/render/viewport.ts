import {
  PerspectiveCamera,
  Scene,
  WebGLRenderer,
} from "@random-mesh/rmsl/scene";

export const MAX_PIXEL_RATIO = 2;

export interface Viewport {
  readonly renderer: WebGLRenderer;
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
  readonly canvas: HTMLCanvasElement;
  readonly resize: () => void;
  readonly render: () => void;
  readonly dispose: () => void;
}

export const createViewport = (canvas: HTMLCanvasElement): Viewport => {
  const renderer = new WebGLRenderer(canvas, { antialias: true, depth: true });
  renderer.setClearColor(0x101014, 1);
  const scene = new Scene();
  const camera = new PerspectiveCamera(38, 1, 0.01, 100);

  const resize = (): void => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    const width = Math.max(1, Math.round(rect.width * ratio));
    const height = Math.max(1, Math.round(rect.height * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      renderer.setSize(width, height);
    }
    camera.aspect = rect.width / rect.height;
    camera.updateProjectionMatrix();
  };

  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  return {
    renderer,
    scene,
    camera,
    canvas,
    resize,
    render: () => renderer.render(scene, camera),
    dispose: () => {
      observer.disconnect();
      renderer.setAnimationLoop(null);
      renderer.dispose();
    },
  };
};
