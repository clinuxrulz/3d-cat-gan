import {
  createSignal,
  For,
  onSettled,
  Show,
} from "solid-js";
import { CatGenerator, makeColourSampler, type CatField } from "./gan/generator";
import { latentFromSeed, gaussian, mulberry32 } from "./lib/random";
import { marchingCubes, keepLargeComponents, type MarchingCubesResult } from "./meshing/marching-cubes";
import { createCatView, type CatView } from "./render/cat-view";
import { Orbit } from "./render/orbit";
import { createViewport, type Viewport } from "./render/viewport";

const MODEL_SPEC = "./models_mixture/catgan.json";
const MODEL_BIN = "./models_mixture/catgan.bin";

interface Stats {
  triangles: number;
  vertices: number;
  milliseconds: number;
}

const emptyStats: Stats = { triangles: 0, vertices: 0, milliseconds: 0 };

const formatTime = (value: number): string =>
  value < 1 ? "<1 ms" : `${Math.round(value)} ms`;

export function App() {
  let canvas!: HTMLCanvasElement;
  let viewport: Viewport | undefined;
  let orbit: Orbit | undefined;
  let catView: CatView | undefined;
  let generator: CatGenerator | undefined;
  let lastMesh: MarchingCubesResult | undefined;

  const [status, setStatus] = createSignal("loading the dream…");
  const [progress, setProgress] = createSignal(0);
  const [ready, setReady] = createSignal(false);
  const [error, setError] = createSignal<string | undefined>();
  const [seed, setSeed] = createSignal(7);
  const [latent, setLatent] = createSignal<Float32Array>(latentFromSeed(7, 107));
  const [stats, setStats] = createSignal<Stats>(emptyStats);
  const [colour, setColour] = createSignal(true);
  const [autoRotate, setAutoRotate] = createSignal(true);
  const [showAbout, setShowAbout] = createSignal(false);
  const [showAllDims, setShowAllDims] = createSignal(false);

  const build = (z: Float32Array, note = ""): void => {
    if (generator === undefined || catView === undefined) return;
    const started = performance.now();
    setStatus(note.length > 0 ? note : "dreaming…");
    // Let the status paint before the heavy matrix multiply and cube walk.
    setTimeout(() => {
      if (generator === undefined || catView === undefined) return;
      try {
        const field: CatField = generator.generate(z);
        const sampler = makeColourSampler(field);
        const mesh = keepLargeComponents(
          marchingCubes({
            resolution: field.resolution,
            field: field.sdf,
            colourAt: sampler,
          }),
        );
        catView.install(mesh);
        lastMesh = mesh;
        setStats({
          triangles: mesh.triangleCount,
          vertices: mesh.vertexCount,
          milliseconds: performance.now() - started,
        });
        setStatus(note.length > 0 ? note : "a fresh cat");
      } catch (cause) {
        setStatus(`could not mesh: ${String(cause)}`);
      }
    }, 16);
  };

  const newSeed = (value: number): void => {
    const next = Math.max(0, Math.floor(value));
    setSeed(next);
    if (generator === undefined) return;
    const z = latentFromSeed(next, generator.spec.latent);
    setLatent(z);
    build(z, `seed ${next}`);
  };

  const randomize = (): void => {
    newSeed(Math.floor(Math.random() * 1_000_000_000));
  };

  const mutate = (): void => {
    if (generator === undefined) return;
    const random = mulberry32(Math.floor(Math.random() * 1_000_000_000));
    const z = new Float32Array(latent());
    for (let i = 0; i < z.length; i++) z[i] += gaussian(random) * 0.22;
    setLatent(z);
    build(z, "mutated");
  };

  const setDimension = (index: number, value: number): void => {
    if (generator === undefined) return;
    const z = new Float32Array(latent());
    z[index] = value;
    setLatent(z);
    build(z, `latent[${index}] = ${value.toFixed(2)}`);
  };

  const allDimensions = (): number[] =>
    Array.from({ length: latent().length }, (_, index) => index);

  const keyDimensions = (): number[] => {
    const ranked = generator?.spec.influential ?? [];
    const valid = Array.from(
      new Set(ranked.filter((index) => index >= 0 && index < latent().length)),
    );
    return valid.length > 0 ? valid : allDimensions().slice(0, 8);
  };

  const visibleDimensions = (): number[] =>
    showAllDims() ? allDimensions() : keyDimensions();

  const toggleColour = (): void => {
    const next = !colour();
    setColour(next);
    if (catView !== undefined) catView.material.useColour = next ? 1 : 0;
  };

  const toggleAutoRotate = (): void => {
    const next = !autoRotate();
    setAutoRotate(next);
    if (orbit !== undefined) orbit.autoRotate = next;
  };

  const exportObj = (): void => {
    if (lastMesh === undefined) return;
    const lines: string[] = [];
    const { positions, normals, colours, indices } = lastMesh;
    for (let i = 0; i < lastMesh.vertexCount; i++) {
      lines.push(
        `v ${positions[i * 3].toFixed(5)} ${positions[i * 3 + 1].toFixed(5)} ${
          positions[i * 3 + 2].toFixed(5)
        } ${colours[i * 3].toFixed(4)} ${colours[i * 3 + 1].toFixed(4)} ${
          colours[i * 3 + 2].toFixed(4)
        }`,
      );
    }
    for (let i = 0; i < lastMesh.vertexCount; i++) {
      lines.push(
        `vn ${normals[i * 3].toFixed(5)} ${normals[i * 3 + 1].toFixed(5)} ${
          normals[i * 3 + 2].toFixed(5)
        }`,
      );
    }
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i]! + 1;
      const b = indices[i + 1]! + 1;
      const c = indices[i + 2]! + 1;
      lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `cat-${seed()}.obj`;
    link.click();
    URL.revokeObjectURL(url);
  };

  onSettled(() => {
    try {
      viewport = createViewport(canvas);
      orbit = new Orbit(viewport.camera);
      orbit.attach(canvas);
      catView = createCatView();
      viewport.scene.add(catView.group);
      viewport.renderer.setAnimationLoop(() => {
        viewport?.render();
      });
    } catch (cause) {
      setError(`WebGL could not start: ${String(cause)}`);
      setStatus("no WebGL in this browser");
      return;
    }

    let alive = true;
    (async () => {
      try {
        const loaded = await CatGenerator.load(MODEL_SPEC, MODEL_BIN, (p) => {
          setProgress(p);
        });
        if (!alive) return;
        generator = loaded;
        setReady(true);
        setProgress(1);
        const z = latentFromSeed(seed(), loaded.spec.latent);
        setLatent(z);
        build(z, "a fresh cat");
      } catch (cause) {
        if (!alive) return;
        setError(String(cause));
        setStatus("no checkpoint found");
      }
    })();

    return () => {
      alive = false;
      orbit?.dispose();
      catView?.dispose();
      viewport?.dispose();
      orbit = undefined;
      catView = undefined;
      viewport = undefined;
    };
  });

  return (
    <div class="shell">
      <canvas ref={canvas} class="stage" aria-label="Generated 3D cat" />

      <header class="masthead">
        <div>
          <p class="eyebrow">signed-distance dream machine</p>
          <h1>3d-cat-gan</h1>
        </div>
        <div class="masthead-actions">
          <button class="ghost" onClick={() => setShowAbout(!showAbout())}>
            {showAbout() ? "close" : "about"}
          </button>
          <button class="primary" onClick={randomize} disabled={!ready()}>
            new cat
          </button>
        </div>
      </header>

      <Show when={showAbout()}>
        <aside class="about panel">
          <h2>A very small cat model</h2>
          <p>
            Each latent slider weights one real cat prototype. A softmax turns
            the weights into a convex combination of real cat coefficients, and
            a frozen rank-48 PCA basis expands that blend into a 64³ signed
            distance field and a 32³ RGB field. Because every output is a blend
            of real cats, there are no off-manifold blobs. Marching cubes turns
            the SDF into the surface you see.
          </p>
          <p>
            The training set is 107 CC0 / CC-BY low-poly felines from{" "}
            <a href="https://poly.pizza" target="_blank" rel="noreferrer">
              Poly Pizza
            </a>{" "}
            and{" "}
            <a href="https://objaverse.allenai.org/" target="_blank" rel="noreferrer">
              Objaverse
            </a>
            , voxelised to signed distance fields. The training scripts and
            attribution live in the repository.
          </p>
          <p>
            The default sliders are the latent axes that move the shape most;
            press “show all” to expose the rest.
          </p>
          <p class="muted">
            Every seed is a different adventure. Some of them are cats.
          </p>
        </aside>
      </Show>

      <section class="controls panel" aria-label="Generator controls">
        <div class="row">
          <label class="seed">
            <span>seed</span>
            <input
              type="number"
              value={seed()}
              min="0"
              onChange={(event) => newSeed(Number(event.currentTarget.value))}
            />
          </label>
          <button class="chip" onClick={randomize} disabled={!ready()}>
            roll
          </button>
          <button class="chip" onClick={mutate} disabled={!ready()}>
            mutate
          </button>
        </div>

        <div class="latent">
          <div class="latent-head">
            <span>latent vector</span>
            <button
              class="chip ghost"
              onClick={() => setShowAllDims(!showAllDims())}
              title={
                showAllDims()
                  ? "hide the less influential dimensions"
                  : "show every latent dimension"
              }
            >
              {showAllDims() ? "hide extras" : `show all ${latent().length}`}
            </button>
            <span class="muted">
              {showAllDims() ? `${latent().length} total` : `${keyDimensions().length} key`}
            </span>
          </div>
          <div class={showAllDims() ? "latent-body all" : "latent-body key"}>
            <For each={visibleDimensions()}>
              {(index) => (
                <label class="slider">
                  <span>{String(index + 1).padStart(3, "0")}</span>
                  <input
                    type="range"
                    min="-3"
                    max="3"
                    step="0.01"
                    value={latent()[index] ?? 0}
                    onInput={(event) =>
                      setDimension(index, Number(event.currentTarget.value))
                    }
                  />
                  <output>
                    {(latent()[index] ?? 0).toFixed(2)}
                  </output>
                </label>
              )}
            </For>
          </div>
        </div>

        <div class="row wrap">
          <button
            class={["chip toggle", { on: colour() }]}
            onClick={toggleColour}
            disabled={!ready()}
          >
            colour field
          </button>
          <button
            class={["chip toggle", { on: autoRotate() }]}
            onClick={toggleAutoRotate}
          >
            turntable
          </button>
          <button class="chip" onClick={exportObj} disabled={!ready()}>
            export .obj
          </button>
        </div>
      </section>

      <section class="readout panel" aria-live="polite">
        <div class="status-line">
          <span class={["dot", { live: ready() }]} />
          <span>{status()}</span>
        </div>
        <Show when={!ready() && error() === undefined}>
          <div class="progress">
            <div style={{ width: `${Math.round(progress() * 100)}%` }} />
          </div>
          <p class="muted">
            {progress() > 0
              ? `loading weights… ${Math.round(progress() * 100)}%`
              : "loading models_mixture/catgan.bin"}
          </p>
        </Show>
        <Show when={error() !== undefined}>
          <p class="error">
            {error()} — run <code>pnpm export:mixture</code> or copy a
            checkpoint into <code>public/models_mixture/</code>.
          </p>
        </Show>
        <div class="stats">
          <span>{stats().triangles.toLocaleString()} triangles</span>
          <span>{stats().vertices.toLocaleString()} vertices</span>
          <span>{formatTime(stats().milliseconds)}</span>
        </div>
      </section>

      <footer class="foot">
        <span>64³ SDF · 32³ colour · marching cubes</span>
        <span class="muted">made on a phone, trained on a CPU</span>
      </footer>
    </div>
  );
}
