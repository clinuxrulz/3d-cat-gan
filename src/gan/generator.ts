/**
 * A tiny int8-quantized MLP generator.
 *
 * The checkpoint is a JSON manifest plus a binary blob. Each layer is either
 * `int8` (weights and a per-output-row scale) or `f32`, and every layer is
 * written in output-major order. Keeping the big output layer quantized means
 * a 64³ generator that would otherwise be 80 MB of float32 is about 17 MB.
 */

export type Activation = "none" | "silu" | "tanh" | "relu";

export interface LayerSpec {
  id: string;
  in: number;
  out: number;
  activation: Activation;
  quantization: "int8" | "f32";
}

export interface ModelSpec {
  format: string;
  latent: number;
  resolution: number;
  colourResolution: number;
  layers: LayerSpec[];
  sdfOutput: "tanh" | "none";
  colourOutput: "sigmoid" | "none";
  /** Multiplies the SDF channel before marching cubes, for tuning. */
  sdfScale?: number;
  training?: Record<string, unknown>;
}

export interface CatField {
  resolution: number;
  colourResolution: number;
  /** `[z][y][x]`, negative inside, positive outside. */
  sdf: Float32Array;
  /** `[c][z][y][x]`, RGB in 0..1 at `colourResolution`. */
  colour: Float32Array;
}

interface LoadedLayer extends LayerSpec {
  weights: Int8Array | Float32Array;
  scales?: Float32Array;
  biases: Float32Array;
}

const readF32 = (
  view: DataView,
  offset: number,
  count: number,
): { values: Float32Array; next: number } => {
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    values[i] = view.getFloat32(offset + i * 4, true);
  }
  return { values, next: offset + count * 4 };
};

const readI8 = (
  view: DataView,
  offset: number,
  count: number,
): { values: Int8Array; next: number } => {
  const values = new Int8Array(count);
  for (let i = 0; i < count; i++) values[i] = view.getInt8(offset + i);
  return { values, next: offset + count };
};

const align4 = (offset: number): number => (offset + 3) & ~3;

const silu = (x: number): number => x / (1 + Math.exp(-x));

const dense = (
  input: Float32Array,
  layer: LoadedLayer,
): Float32Array => {
  const { in: inputSize, out: outputSize } = layer;
  const output = new Float32Array(outputSize);
  const weights = layer.weights;
  const biases = layer.biases;
  const scales = layer.scales;

  if (weights instanceof Int8Array && scales !== undefined) {
    for (let o = 0; o < outputSize; o++) {
      const row = o * inputSize;
      let sum = 0;
      for (let i = 0; i < inputSize; i++) {
        sum += (input[i] as number) * (weights[row + i] as number);
      }
      let value = sum * (scales[o] as number) + (biases[o] as number);
      if (layer.activation === "silu") value = silu(value);
      else if (layer.activation === "tanh") value = Math.tanh(value);
      else if (layer.activation === "relu") value = Math.max(0, value);
      output[o] = value;
    }
    return output;
  }

  const fpWeights = weights as Float32Array;
  for (let o = 0; o < outputSize; o++) {
    const row = o * inputSize;
    let sum = 0;
    for (let i = 0; i < inputSize; i++) {
      sum += (input[i] as number) * (fpWeights[row + i] as number);
    }
    let value = sum + (biases[o] as number);
    if (layer.activation === "silu") value = silu(value);
    else if (layer.activation === "tanh") value = Math.tanh(value);
    else if (layer.activation === "relu") value = Math.max(0, value);
    output[o] = value;
  }
  return output;
};

const parseBinary = (
  buffer: ArrayBuffer,
  layers: LayerSpec[],
): LoadedLayer[] => {
  const view = new DataView(buffer);
  let offset = 0;
  const loaded: LoadedLayer[] = [];
  for (const spec of layers) {
    if (spec.quantization === "int8") {
      const scales = readF32(view, offset, spec.out);
      offset = scales.next;
      const biases = readF32(view, offset, spec.out);
      offset = biases.next;
      const weights = readI8(view, offset, spec.out * spec.in);
      offset = align4(weights.next);
      loaded.push({
        ...spec,
        scales: scales.values,
        biases: biases.values,
        weights: weights.values,
      });
    } else {
      const biases = readF32(view, offset, spec.out);
      offset = biases.next;
      const weights = readF32(view, offset, spec.out * spec.in);
      offset = align4(weights.next);
      loaded.push({
        ...spec,
        biases: biases.values,
        weights: weights.values,
      });
    }
  }
  if (offset > buffer.byteLength) {
    throw new Error("catgan.bin is shorter than its manifest describes");
  }
  return loaded;
};

export class CatGenerator {
  readonly spec: ModelSpec;
  private readonly trunk: LoadedLayer[];
  private readonly sdfHead: LoadedLayer[];
  private readonly colourHead: LoadedLayer[];

  private constructor(spec: ModelSpec, layers: LoadedLayer[]) {
    this.spec = spec;
    this.trunk = layers.filter((layer) => layer.id.startsWith("trunk."));
    this.sdfHead = layers.filter((layer) => layer.id.startsWith("sdf."));
    this.colourHead = layers.filter((layer) => layer.id.startsWith("colour."));
    if (this.trunk.length === 0) throw new Error("checkpoint has no trunk");
    if (this.sdfHead.length === 0) throw new Error("checkpoint has no SDF head");
    if (this.colourHead.length === 0) {
      throw new Error("checkpoint has no colour head");
    }
  }

  static async load(
    specUrl: string,
    binaryUrl: string,
    onProgress?: (fraction: number) => void,
  ): Promise<CatGenerator> {
    const specResponse = await fetch(specUrl);
    if (!specResponse.ok) {
      throw new Error(`could not load ${specUrl}: ${specResponse.status}`);
    }
    const spec = (await specResponse.json()) as ModelSpec;

    const binaryResponse = await fetch(binaryUrl);
    if (!binaryResponse.ok) {
      throw new Error(`could not load ${binaryUrl}: ${binaryResponse.status}`);
    }
    const total = Number(binaryResponse.headers.get("content-length") ?? 0);
    let buffer: ArrayBuffer;
    if (binaryResponse.body === null) {
      buffer = await binaryResponse.arrayBuffer();
      onProgress?.(1);
    } else {
      const reader = binaryResponse.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value !== undefined) {
          chunks.push(value);
          received += value.byteLength;
          if (total > 0) onProgress?.(received / total);
        }
      }
      const merged = new Uint8Array(received);
      let at = 0;
      for (const chunk of chunks) {
        merged.set(chunk, at);
        at += chunk.byteLength;
      }
      buffer = merged.buffer;
    }

    return new CatGenerator(spec, parseBinary(buffer, spec.layers));
  }

  private run(
    layers: LoadedLayer[],
    input: Float32Array,
  ): Float32Array {
    let value = input;
    for (const layer of layers) value = dense(value, layer);
    return value;
  }

  /**
   * Generates one cat. The returned arrays are fresh; the caller owns them.
   */
  generate(z: Float32Array): CatField {
    if (z.length !== this.spec.latent) {
      throw new Error(`latent has ${z.length} values, expected ${this.spec.latent}`);
    }
    const trunk = this.run(this.trunk, z);
    const sdfRaw = this.run(this.sdfHead, trunk);
    const colourRaw = this.run(this.colourHead, trunk);

    const n = this.spec.resolution;
    const c = this.spec.colourResolution;
    const sdf = new Float32Array(n * n * n);
    const scale = this.spec.sdfScale ?? 1;
    for (let i = 0; i < sdf.length; i++) {
      const raw = (sdfRaw[i] as number) * scale;
      sdf[i] = this.spec.sdfOutput === "tanh" ? Math.tanh(raw) : raw;
    }

    const colour = new Float32Array(c * c * c * 3);
    const count = c * c * c;
    for (let i = 0; i < count; i++) {
      for (let channel = 0; channel < 3; channel++) {
        const raw = colourRaw[channel * count + i] as number;
        colour[channel * count + i] =
          this.spec.colourOutput === "sigmoid"
            ? 1 / (1 + Math.exp(-raw))
            : raw;
      }
    }

    return {
      resolution: n,
      colourResolution: c,
      sdf,
      colour,
    };
  }
}

/** Trilinear sampler for the channel-major colour volume. */
export const makeColourSampler = (
  field: CatField,
): ((x: number, y: number, z: number) => readonly [number, number, number]) => {
  const n = field.colourResolution;
  const values = field.colour;
  const at = (channel: number, ix: number, iy: number, iz: number): number =>
    values[channel * n * n * n + (iz * n + iy) * n + ix] as number;

  return (x, y, z) => {
    const gx = ((x + 1) * 0.5) * (n - 1);
    const gy = ((y + 1) * 0.5) * (n - 1);
    const gz = ((z + 1) * 0.5) * (n - 1);
    const x0 = Math.min(n - 2, Math.max(0, Math.floor(gx)));
    const y0 = Math.min(n - 2, Math.max(0, Math.floor(gy)));
    const z0 = Math.min(n - 2, Math.max(0, Math.floor(gz)));
    const fx = Math.min(1, Math.max(0, gx - x0));
    const fy = Math.min(1, Math.max(0, gy - y0));
    const fz = Math.min(1, Math.max(0, gz - z0));
    const out: [number, number, number] = [0, 0, 0];
    for (let channel = 0; channel < 3; channel++) {
      const c00 = at(channel, x0, y0, z0) * (1 - fx) + at(channel, x0 + 1, y0, z0) * fx;
      const c10 =
        at(channel, x0, y0 + 1, z0) * (1 - fx) + at(channel, x0 + 1, y0 + 1, z0) * fx;
      const c01 =
        at(channel, x0, y0, z0 + 1) * (1 - fx) + at(channel, x0 + 1, y0, z0 + 1) * fx;
      const c11 =
        at(channel, x0, y0 + 1, z0 + 1) * (1 - fx) +
        at(channel, x0 + 1, y0 + 1, z0 + 1) * fx;
      const c0 = c00 * (1 - fy) + c10 * fy;
      const c1 = c01 * (1 - fy) + c11 * fy;
      out[channel] = c0 * (1 - fz) + c1 * fz;
    }
    return out;
  };
};
