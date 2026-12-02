import type { PerspectiveCamera } from "@random-mesh/rmsl/scene";

export interface OrbitState {
  theta: number;
  phi: number;
  radius: number;
  target: { x: number; y: number; z: number };
}

const MIN_PHI = 0.05;
const MAX_PHI = Math.PI - 0.05;
const MIN_RADIUS = 0.9;
const MAX_RADIUS = 12;

/**
 * A small orbit controller: drag to turn, wheel/pinch to zoom, and a gentle
 * auto-rotation that stops while the hand is on the canvas.
 */
export class Orbit {
  readonly state: OrbitState = {
    theta: 0.75,
    phi: 1.22,
    radius: 3.2,
    target: { x: 0, y: 0, z: 0 },
  };

  private detach: (() => void) | undefined;
  private pointers = new Map<number, { x: number; y: number }>();
  private previous = { x: 0, y: 0 };
  private previousPinch = 0;
  private dragging = false;
  autoRotate = true;

  constructor(private readonly camera: PerspectiveCamera) {
    this.apply();
  }

  frame(radius = 3.2): void {
    this.state.radius = radius;
    this.apply();
  }

  private apply(): void {
    const { theta, phi, radius, target } = this.state;
    const sinPhi = Math.sin(phi);
    this.camera.position.set(
      target.x + radius * sinPhi * Math.sin(theta),
      target.y + radius * Math.cos(phi),
      target.z + radius * sinPhi * Math.cos(theta),
    );
    this.camera.lookAt(target.x, target.y, target.z);
  }

  attach(canvas: HTMLCanvasElement): void {
    this.detach?.();

    const down = (event: PointerEvent): void => {
      canvas.setPointerCapture(event.pointerId);
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      this.previous = { x: event.clientX, y: event.clientY };
      this.dragging = true;
      this.autoRotate = false;
      if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        this.previousPinch = Math.hypot(a!.x - b!.x, a!.y - b!.y);
      }
    };

    const move = (event: PointerEvent): void => {
      if (!this.pointers.has(event.pointerId)) return;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });

      if (this.pointers.size === 1) {
        const dx = event.clientX - this.previous.x;
        const dy = event.clientY - this.previous.y;
        this.previous = { x: event.clientX, y: event.clientY };
        this.state.theta -= dx * 0.008;
        this.state.phi = Math.min(
          MAX_PHI,
          Math.max(MIN_PHI, this.state.phi - dy * 0.008),
        );
        this.apply();
      } else if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const pinch = Math.hypot(a!.x - b!.x, a!.y - b!.y);
        if (this.previousPinch > 0) {
          const ratio = this.previousPinch / pinch;
          this.state.radius = Math.min(
            MAX_RADIUS,
            Math.max(MIN_RADIUS, this.state.radius * ratio),
          );
          this.apply();
        }
        this.previousPinch = pinch;
      }
    };

    const up = (event: PointerEvent): void => {
      this.pointers.delete(event.pointerId);
      if (this.pointers.size < 2) this.previousPinch = 0;
      if (this.pointers.size === 0) {
        this.dragging = false;
        this.autoRotate = true;
      }
    };

    const wheel = (event: WheelEvent): void => {
      event.preventDefault();
      const delta = event.ctrlKey ? event.deltaY * 0.01 : event.deltaY * 0.0015;
      this.state.radius = Math.min(
        MAX_RADIUS,
        Math.max(MIN_RADIUS, this.state.radius * Math.exp(delta)),
      );
      this.apply();
    };

    canvas.addEventListener("pointerdown", down);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", wheel, { passive: false });

    let last = performance.now();
    const tick = (now: number): void => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (this.autoRotate && !this.dragging) {
        this.state.theta += dt * 0.16;
        this.apply();
      }
      this.detach = () => {
        canvas.removeEventListener("pointerdown", down);
        canvas.removeEventListener("pointermove", move);
        canvas.removeEventListener("pointerup", up);
        canvas.removeEventListener("pointercancel", up);
        canvas.removeEventListener("wheel", wheel);
        if (this.frameHandle !== undefined) cancelAnimationFrame(this.frameHandle);
      };
      this.frameHandle = requestAnimationFrame(tick);
    };
    this.frameHandle = requestAnimationFrame(tick);
  }

  private frameHandle: number | undefined;

  dispose(): void {
    this.detach?.();
    this.detach = undefined;
  }
}
