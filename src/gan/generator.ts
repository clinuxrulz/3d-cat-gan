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

export interface TrieSpec {
  depth: number;
  beta: number;
  gateMode: "hyperplane" | "path";
  pathProj: boolean;
  leafMode: "static" | "linear" | "shared";
  expertActivation: "tanh" | "relu" | "none";
  bound: "leaf" | "output" | "none";
  outDim: number;
  rankSdf: number;
  rankColour: number;
  gateRows: number;
  numInternal: number;
  numLeaves: number;
  pathScale: number[] | null;
  residual: boolean;
  hasLeafOutBias: boolean;
}

export interface ModelSpec {
  format: string;
  generator?: "mlp" | "trie";
  latent: number;
  resolution: number;
  colourResolution: number;
  layers: LayerSpec[];
  sdfOutput: "tanh" | "none";
  colourOutput: "sigmoid" | "none";
  /** Multiplies the SDF channel before marching cubes, for tuning. */
  sdfScale?: number;
  /** Latent axes that move the decoded shape most, best first. */
  influential?: number[];
  trie?: TrieSpec;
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

interface LoadedTrie {
  gateW?: Float32Array;
  gateB: Float32Array;
  pathW?: Float32Array;
  leafTheta?: Float32Array;
  sharedW?: Float32Array;
  leafB?: Float32Array;
  leafW?: Float32Array;
  residualW?: Float32Array;
  residualB?: Float32Array;
  leafOutBias?: Float32Array;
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

const activateValue = (x: number, mode: string): number => {
  if (mode === "tanh") return Math.tanh(x);
  if (mode === "relu") return Math.max(0, x);
  return x;
};

const applyActivation = (values: Float32Array, mode: string): void => {
  if (mode === "softmax") {
    let max = -Infinity;
    for (let i = 0; i < values.length; i++) {
      if ((values[i] as number) > max) max = values[i] as number;
    }
    let total = 0;
    for (let i = 0; i < values.length; i++) {
      const value = Math.exp((values[i] as number) - max);
      values[i] = value;
      total += value;
    }
    for (let i = 0; i < values.length; i++) {
      values[i] = (values[i] as number) / total;
    }
    return;
  }
  for (let i = 0; i < values.length; i++) {
    const value = values[i] as number;
    if (mode === "silu") values[i] = silu(value);
    else if (mode === "tanh") values[i] = Math.tanh(value);
    else if (mode === "relu") values[i] = Math.max(0, value);
  }
};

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
      output[o] = sum * (scales[o] as number) + (biases[o] as number);
    }
    applyActivation(output, layer.activation);
    return output;
  }

  const fpWeights = weights as Float32Array;
  for (let o = 0; o < outputSize; o++) {
    const row = o * inputSize;
    let sum = 0;
    for (let i = 0; i < inputSize; i++) {
      sum += (input[i] as number) * (fpWeights[row + i] as number);
    }
    output[o] = sum + (biases[o] as number);
  }
  applyActivation(output, layer.activation);
  return output;
};

const parseBinary = (
  buffer: ArrayBuffer,
  layers: LayerSpec[],
  startOffset = 0,
): LoadedLayer[] => {
  const view = new DataView(buffer);
  let offset = startOffset;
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

/**
 * The trie section is plain float32 in a fixed order derived from the
 * manifest, because the whole trunk is only a few thousand parameters.
 * The big PCA basis layers still use the int8 format and follow it.
 */
const parseTrie = (
  buffer: ArrayBuffer,
  spec: ModelSpec,
): { trie: LoadedTrie; next: number } => {
  const trieSpec = spec.trie;
  if (trieSpec === undefined) throw new Error("trie manifest has no trie spec");
  const view = new DataView(buffer);
  let offset = 0;
  const read = (count: number): Float32Array => {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      values[i] = view.getFloat32(offset + i * 4, true);
    }
    offset += count * 4;
    return values;
  };

  const trie: LoadedTrie = { gateB: new Float32Array(0) };
  if (trieSpec.gateMode === "hyperplane") {
    trie.gateW = read(trieSpec.gateRows * spec.latent);
  }
  trie.gateB = read(trieSpec.gateRows);
  if (trieSpec.gateMode === "path" && trieSpec.pathProj) {
    trie.pathW = read(trieSpec.depth * spec.latent);
  }
  if (trieSpec.leafMode === "static") {
    trie.leafTheta = read(trieSpec.numLeaves * trieSpec.outDim);
  } else if (trieSpec.leafMode === "shared") {
    trie.sharedW = read(trieSpec.outDim * spec.latent);
    trie.leafB = read(trieSpec.numLeaves * trieSpec.outDim);
  } else {
    trie.leafB = read(trieSpec.numLeaves * trieSpec.outDim);
    trie.leafW = read(
      trieSpec.numLeaves * trieSpec.outDim * spec.latent,
    );
  }
  if (trieSpec.residual) {
    trie.residualW = read(trieSpec.outDim * spec.latent);
    trie.residualB = read(trieSpec.outDim);
  }
  if (trieSpec.hasLeafOutBias) {
    trie.leafOutBias = read(trieSpec.numLeaves * trieSpec.outDim);
  }
  return { trie, next: align4(offset) };
};

export class CatGenerator {
  readonly spec: ModelSpec;
  private readonly trunk: LoadedLayer[];
  private readonly sdfHead: LoadedLayer[];
  private readonly colourHead: LoadedLayer[];
  private readonly trie?: LoadedTrie;

  private constructor(
    spec: ModelSpec,
    layers: LoadedLayer[],
    trie?: LoadedTrie,
  ) {
    this.spec = spec;
    this.trie = trie;
    this.trunk = layers.filter((layer) => layer.id.startsWith("trunk."));
    this.sdfHead = layers.filter((layer) => layer.id.startsWith("sdf."));
    this.colourHead = layers.filter((layer) => layer.id.startsWith("colour."));
    if (trie === undefined && this.trunk.length === 0) {
      throw new Error("checkpoint has no trunk");
    }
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

    if (spec.generator === "trie") {
      const parsed = parseTrie(buffer, spec);
      const layers = parseBinary(buffer, spec.layers, parsed.next);
      return new CatGenerator(spec, layers, parsed.trie);
    }
    return new CatGenerator(spec, parseBinary(buffer, spec.layers));
  }

  /** Build directly from an already-loaded manifest and binary. */
  static fromBuffers(spec: ModelSpec, buffer: ArrayBuffer): CatGenerator {
    if (spec.generator === "trie") {
      const parsed = parseTrie(buffer, spec);
      const layers = parseBinary(buffer, spec.layers, parsed.next);
      return new CatGenerator(spec, layers, parsed.trie);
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
    if (this.trie !== undefined) return this.generateTrie(z);

    const trunk = this.run(this.trunk, z);
    const sdfRaw = this.run(this.sdfHead, trunk);
    const colourRaw = this.run(this.colourHead, trunk);
    return this.finishField(sdfRaw, colourRaw);
  }

  /** Apply the output conventions shared by both generator families. */
  private finishField(
    sdfRaw: Float32Array,
    colourRaw: Float32Array,
  ): CatField {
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

    return { resolution: n, colourResolution: c, sdf, colour };
  }

  /**
   * Soft-trie forward pass. The latent either drives learned hyperplanes or
   * acts as a soft address: each depth reads one path coordinate, the route
   * probabilities weight the leaf prototypes, and the frozen PCA basis turns
   * the mixed coefficients into the voxel field.
   */
  private generateTrie(z: Float32Array): CatField {
    const spec = this.spec;
    const trieSpec = spec.trie;
    const trie = this.trie;
    if (trieSpec === undefined || trie === undefined) {
      throw new Error("trie generator is missing its spec");
    }
    const latent = spec.latent;
    const depth = trieSpec.depth;
    const internal = trieSpec.numInternal;
    const leaves = trieSpec.numLeaves;
    const outDim = trieSpec.outDim;

    const gateLogits = new Float32Array(trieSpec.gateRows);
    if (trieSpec.gateMode === "hyperplane") {
      const gateW = trie.gateW;
      if (gateW === undefined) throw new Error("trie is missing gate_w");
      for (let i = 0; i < trieSpec.gateRows; i++) {
        let sum = 0;
        const row = i * latent;
        for (let k = 0; k < latent; k++) {
          sum += (gateW[row + k] as number) * (z[k] as number);
        }
        gateLogits[i] = sum + (trie.gateB[i] as number);
      }
    } else {
      const pathLogits = new Float32Array(depth);
      if (trieSpec.pathProj) {
        const pathW = trie.pathW;
        if (pathW === undefined) throw new Error("trie is missing path_w");
        for (let d = 0; d < depth; d++) {
          let sum = 0;
          const row = d * latent;
          for (let k = 0; k < latent; k++) {
            sum += (pathW[row + k] as number) * (z[k] as number);
          }
          pathLogits[d] = sum;
        }
      } else {
        for (let d = 0; d < depth; d++) pathLogits[d] = z[d] as number;
      }
      for (let i = 0; i < trieSpec.gateRows; i++) {
        gateLogits[i] = trie.gateB[i] as number;
      }
      const pathScale = trieSpec.pathScale;
      if (pathScale === null) throw new Error("trie is missing pathScale");
      for (let i = 1; i < trieSpec.gateRows; i++) {
        const level = Math.floor(Math.log2(i));
        gateLogits[i] =
          (gateLogits[i] as number) +
          (pathScale[level] as number) * (pathLogits[level] as number);
      }
    }

    // route[1] is the root; the children of i are 2i and 2i+1.
    const route = new Float32Array(2 * leaves);
    route[1] = 1;
    for (let i = 1; i <= internal; i++) {
      const p = 1 / (1 + Math.exp(-trieSpec.beta * (gateLogits[i] as number)));
      route[2 * i] = (route[i] as number) * (1 - p);
      route[2 * i + 1] = (route[i] as number) * p;
    }
    const firstLeaf = internal + 1;

    const values = new Float32Array(leaves * outDim);
    if (trieSpec.leafMode === "static") {
      const theta = trie.leafTheta;
      if (theta === undefined) throw new Error("trie is missing leaf_theta");
      for (let i = 0; i < leaves * outDim; i++) {
        values[i] = activateValue(
          theta[i] as number,
          trieSpec.expertActivation,
        );
      }
    } else if (trieSpec.leafMode === "shared") {
      const sharedW = trie.sharedW;
      const leafB = trie.leafB;
      if (sharedW === undefined || leafB === undefined) {
        throw new Error("trie is missing shared_w/leaf_b");
      }
      const base = new Float32Array(outDim);
      for (let o = 0; o < outDim; o++) {
        let sum = 0;
        const row = o * latent;
        for (let k = 0; k < latent; k++) {
          sum += (sharedW[row + k] as number) * (z[k] as number);
        }
        base[o] = sum;
      }
      for (let l = 0; l < leaves; l++) {
        for (let o = 0; o < outDim; o++) {
          values[l * outDim + o] = activateValue(
            (base[o] as number) + (leafB[l * outDim + o] as number),
            trieSpec.expertActivation,
          );
        }
      }
    } else {
      const leafW = trie.leafW;
      const leafB = trie.leafB;
      if (leafW === undefined || leafB === undefined) {
        throw new Error("trie is missing leaf_w/leaf_b");
      }
      for (let l = 0; l < leaves; l++) {
        for (let o = 0; o < outDim; o++) {
          let sum = 0;
          const row = (l * outDim + o) * latent;
          for (let k = 0; k < latent; k++) {
            sum += (leafW[row + k] as number) * (z[k] as number);
          }
          values[l * outDim + o] = activateValue(
            sum + (leafB[l * outDim + o] as number),
            trieSpec.expertActivation,
          );
        }
      }
    }

    const leafOutBias = trie.leafOutBias;
    if (leafOutBias !== undefined) {
      for (let i = 0; i < leaves * outDim; i++) {
        values[i] = (values[i] as number) + (leafOutBias[i] as number);
      }
    }

    const coefficients = new Float32Array(outDim);
    for (let l = 0; l < leaves; l++) {
      const weight = route[firstLeaf + l] as number;
      if (weight === 0) continue;
      const offset = l * outDim;
      for (let o = 0; o < outDim; o++) {
        coefficients[o] =
          (coefficients[o] as number) +
          weight * (values[offset + o] as number);
      }
    }
    const residualW = trie.residualW;
    const residualB = trie.residualB;
    if (residualW !== undefined && residualB !== undefined) {
      for (let o = 0; o < outDim; o++) {
        let sum = 0;
        const row = o * latent;
        for (let k = 0; k < latent; k++) {
          sum += (residualW[row + k] as number) * (z[k] as number);
        }
        coefficients[o] =
          (coefficients[o] as number) + sum + (residualB[o] as number);
      }
    }

    if (trieSpec.bound === "output") {
      for (let o = 0; o < outDim; o++) {
        coefficients[o] = Math.tanh(coefficients[o] as number);
      }
    }

    const sdfRaw = this.run(
      this.sdfHead,
      coefficients.subarray(0, trieSpec.rankSdf),
    );
    const colourRaw = this.run(
      this.colourHead,
      coefficients.subarray(trieSpec.rankSdf, outDim),
    );
    return this.finishField(sdfRaw, colourRaw);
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
