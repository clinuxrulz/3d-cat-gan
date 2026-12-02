/**
 * A compact marching-cubes implementation for a regular scalar grid.
 *
 * The 256-case table and the corner/edge numbering are the Lorensen–Bourke
 * convention, adapted from the `sdf-modeller` app in the Big Mesh Studios
 * repository. Negative samples are inside, positive samples are outside.
 *
 * Vertices are welded by grid edge so neighbouring cells share a vertex. Each
 * vertex gets a colour sampled trilinearly from the colour field and a normal
 * sampled from the SDF gradient, which is smoother than averaging face normals
 * on a 64³ grid.
 */

export const CORNER_OFFSETS = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [1, 1, 1],
  [0, 1, 1],
] as const;

export const EDGE_CORNERS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 0],
  [4, 5],
  [5, 6],
  [6, 7],
  [7, 4],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
] as const;

const edgeAxis = (edge: number): number => (edge < 8 ? edge & 1 : 2);

export const EDGE_MASK: Int32Array = (() => {
  const masks = new Int32Array(256);
  for (let pattern = 0; pattern < 256; pattern++) {
    let mask = 0;
    for (let edge = 0; edge < 12; edge++) {
      const [a, b] = EDGE_CORNERS[edge] as readonly [number, number];
      if (((pattern >> a) & 1) !== ((pattern >> b) & 1)) mask |= 1 << edge;
    }
    masks[pattern] = mask;
  }
  return masks;
})();

/**
 * Lorensen–Bourke triangle table, as text so it can be read against the
 * reference table. `TRI_TABLE` validates every entry on load.
 */
const TRI_TABLE_SOURCE = [
  "",
  "0 8 3",
  "0 1 9",
  "1 8 3 9 8 1",
  "1 2 10",
  "0 8 3 1 2 10",
  "9 2 10 0 2 9",
  "2 8 3 2 10 8 10 9 8",
  "3 11 2",
  "0 11 2 8 11 0",
  "1 9 0 2 3 11",
  "1 11 2 1 9 11 9 8 11",
  "3 10 1 11 10 3",
  "0 10 1 0 8 10 8 11 10",
  "3 9 0 3 11 9 11 10 9",
  "9 8 10 10 8 11",
  "4 7 8",
  "4 3 0 7 3 4",
  "0 1 9 8 4 7",
  "4 1 9 4 7 1 7 3 1",
  "1 2 10 8 4 7",
  "3 4 7 3 0 4 1 2 10",
  "9 2 10 9 0 2 8 4 7",
  "2 10 9 2 9 7 2 7 3 7 9 4",
  "8 4 7 3 11 2",
  "11 4 7 11 2 4 2 0 4",
  "9 0 1 8 4 7 2 3 11",
  "4 7 11 9 4 11 9 11 2 9 2 1",
  "3 10 1 3 11 10 7 8 4",
  "1 11 10 1 4 11 1 0 4 7 11 4",
  "4 7 8 9 0 11 9 11 10 11 0 3",
  "4 7 11 4 11 9 9 11 10",
  "9 5 4",
  "9 5 4 0 8 3",
  "0 5 4 1 5 0",
  "8 5 4 8 3 5 3 1 5",
  "1 2 10 9 5 4",
  "3 0 8 1 2 10 4 9 5",
  "5 2 10 5 4 2 4 0 2",
  "2 10 5 3 2 5 3 5 4 3 4 8",
  "9 5 4 2 3 11",
  "0 11 2 0 8 11 4 9 5",
  "0 5 4 0 1 5 2 3 11",
  "2 1 5 2 5 8 2 8 11 4 8 5",
  "10 3 11 10 1 3 9 5 4",
  "4 9 5 0 8 1 8 10 1 8 11 10",
  "5 4 0 5 0 11 5 11 10 11 0 3",
  "5 4 8 5 8 10 10 8 11",
  "9 7 8 5 7 9",
  "9 3 0 9 5 3 5 7 3",
  "0 7 8 0 1 7 1 5 7",
  "1 5 3 3 5 7",
  "9 7 8 9 5 7 10 1 2",
  "10 1 2 9 5 0 5 3 0 5 7 3",
  "8 0 2 8 2 5 8 5 7 10 5 2",
  "2 10 5 2 5 3 3 5 7",
  "7 9 5 7 8 9 3 11 2",
  "9 5 7 9 7 2 9 2 0 2 7 11",
  "2 3 11 0 1 8 1 7 8 1 5 7",
  "11 2 1 11 1 7 7 1 5",
  "9 5 8 8 5 7 10 1 3 10 3 11",
  "5 7 0 5 0 9 7 11 0 1 0 10 11 10 0",
  "11 10 0 11 0 3 10 5 0 8 0 7 5 7 0",
  "11 10 5 7 11 5",
  "10 6 5",
  "0 8 3 5 10 6",
  "9 0 1 5 10 6",
  "1 8 3 1 9 8 5 10 6",
  "1 6 5 2 6 1",
  "1 6 5 1 2 6 3 0 8",
  "9 6 5 9 0 6 0 2 6",
  "5 9 8 5 8 2 5 2 6 3 2 8",
  "2 3 11 10 6 5",
  "11 0 8 11 2 0 10 6 5",
  "0 1 9 2 3 11 5 10 6",
  "5 10 6 1 9 2 9 11 2 9 8 11",
  "6 3 11 6 5 3 5 1 3",
  "0 8 11 0 11 5 0 5 1 5 11 6",
  "3 11 6 0 3 6 0 6 5 0 5 9",
  "6 5 9 6 9 11 11 9 8",
  "5 10 6 4 7 8",
  "4 3 0 4 7 3 6 5 10",
  "1 9 0 5 10 6 8 4 7",
  "10 6 5 1 9 7 1 7 3 7 9 4",
  "6 1 2 6 5 1 4 7 8",
  "1 2 5 5 2 6 3 0 4 3 4 7",
  "8 4 7 9 0 5 0 6 5 0 2 6",
  "7 3 9 7 9 4 3 2 9 5 9 6 2 6 9",
  "3 11 2 7 8 4 10 6 5",
  "5 10 6 4 7 2 4 2 0 2 7 11",
  "0 1 9 4 7 8 2 3 11 5 10 6",
  "9 2 1 9 11 2 9 4 11 7 11 4 5 10 6",
  "8 4 7 3 11 5 3 5 1 5 11 6",
  "5 1 11 5 11 6 1 0 11 7 11 4 0 4 11",
  "0 5 9 0 6 5 0 3 6 11 6 3 8 4 7",
  "6 5 9 6 9 11 4 7 9 7 11 9",
  "10 4 9 6 4 10",
  "4 10 6 4 9 10 0 8 3",
  "10 0 1 10 6 0 6 4 0",
  "8 3 1 8 1 6 8 6 4 6 1 10",
  "1 4 9 1 2 4 2 6 4",
  "3 0 8 1 2 9 2 4 9 2 6 4",
  "0 2 4 4 2 6",
  "8 3 2 8 2 4 4 2 6",
  "10 4 9 10 6 4 11 2 3",
  "0 8 2 2 8 11 4 9 10 4 10 6",
  "3 11 2 0 1 6 0 6 4 6 1 10",
  "6 4 1 6 1 10 4 8 1 2 1 11 8 11 1",
  "9 6 4 9 3 6 9 1 3 11 6 3",
  "8 11 1 8 1 0 11 6 1 9 1 4 6 4 1",
  "3 11 6 3 6 0 0 6 4",
  "6 4 8 11 6 8",
  "7 10 6 7 8 10 8 9 10",
  "0 7 3 0 10 7 0 9 10 6 7 10",
  "10 6 7 1 10 7 1 7 8 1 8 0",
  "10 6 7 10 7 1 1 7 3",
  "1 2 6 1 6 8 1 8 9 8 6 7",
  "2 6 9 2 9 1 6 7 9 0 9 3 7 3 9",
  "7 8 0 7 0 6 6 0 2",
  "7 3 2 6 7 2",
  "2 3 11 10 6 8 10 8 9 8 6 7",
  "2 0 7 2 7 11 0 9 7 6 7 10 9 10 7",
  "1 8 0 1 7 8 1 10 7 6 7 10 2 3 11",
  "11 2 1 11 1 7 10 6 1 6 7 1",
  "8 9 6 8 6 7 9 1 6 11 6 3 1 3 6",
  "0 9 1 11 6 7",
  "7 8 0 7 0 6 3 11 0 11 6 0",
  "7 11 6",
  "7 6 11",
  "3 0 8 11 7 6",
  "0 1 9 11 7 6",
  "8 1 9 8 3 1 11 7 6",
  "10 1 2 6 11 7",
  "1 2 10 3 0 8 6 11 7",
  "2 9 0 2 10 9 6 11 7",
  "6 11 7 2 10 3 10 8 3 10 9 8",
  "7 2 3 6 2 7",
  "7 0 8 7 6 0 6 2 0",
  "2 7 6 2 3 7 0 1 9",
  "1 6 2 1 8 6 1 9 8 8 7 6",
  "10 7 6 10 1 7 1 3 7",
  "10 7 6 1 7 10 1 8 7 1 0 8",
  "0 3 7 0 7 10 0 10 9 6 10 7",
  "7 6 10 7 10 8 8 10 9",
  "6 8 4 11 8 6",
  "3 6 11 3 0 6 0 4 6",
  "8 6 11 8 4 6 9 0 1",
  "9 4 6 9 6 3 9 3 1 11 3 6",
  "6 8 4 6 11 8 2 10 1",
  "1 2 10 3 0 11 0 6 11 0 4 6",
  "4 11 8 4 6 11 0 2 9 2 10 9",
  "10 9 3 10 3 2 9 4 3 11 3 6 4 6 3",
  "8 2 3 8 4 2 4 6 2",
  "0 4 2 4 6 2",
  "1 9 0 2 3 4 2 4 6 4 3 8",
  "1 9 4 1 4 2 2 4 6",
  "8 1 3 8 6 1 8 4 6 6 10 1",
  "10 1 0 10 0 6 6 0 4",
  "4 6 3 4 3 8 6 10 3 0 3 9 10 9 3",
  "10 9 4 6 10 4",
  "4 9 5 7 6 11",
  "0 8 3 4 9 5 11 7 6",
  "5 0 1 5 4 0 7 6 11",
  "11 7 6 8 3 4 3 5 4 3 1 5",
  "9 5 4 10 1 2 7 6 11",
  "6 11 7 1 2 10 0 8 3 4 9 5",
  "7 6 11 5 4 10 4 2 10 4 0 2",
  "3 4 8 3 5 4 3 2 5 10 5 2 11 7 6",
  "7 2 3 7 6 2 5 4 9",
  "9 5 4 0 8 6 0 6 2 6 8 7",
  "3 6 2 3 7 6 1 5 0 5 4 0",
  "6 2 8 6 8 7 2 1 8 4 8 5 1 5 8",
  "9 5 4 10 1 6 1 7 6 1 3 7",
  "1 6 10 1 7 6 1 0 7 8 7 0 9 5 4",
  "4 0 10 4 10 5 0 3 10 6 10 7 3 7 10",
  "7 6 10 7 10 8 5 4 10 4 8 10",
  "6 9 5 6 11 9 11 8 9",
  "3 6 11 0 6 3 0 5 6 0 9 5",
  "0 11 8 0 5 11 0 1 5 5 6 11",
  "6 11 3 6 3 5 5 3 1",
  "1 2 10 9 5 11 9 11 8 11 5 6",
  "0 11 3 0 6 11 0 9 6 5 6 9 1 2 10",
  "11 8 5 11 5 6 8 0 5 10 5 2 0 2 5",
  "6 11 3 6 3 5 2 10 3 10 5 3",
  "5 8 9 5 2 8 5 6 2 3 8 2",
  "9 5 6 9 6 0 0 6 2",
  "1 5 8 1 8 0 5 6 8 3 8 2 6 2 8",
  "1 5 6 2 1 6",
  "1 3 6 1 6 10 3 8 6 5 6 9 8 9 6",
  "10 1 0 10 0 6 9 5 0 5 6 0",
  "0 3 8 5 6 10",
  "10 5 6",
  "11 5 10 7 5 11",
  "11 5 10 11 7 5 8 3 0",
  "5 11 7 5 10 11 1 9 0",
  "10 7 5 10 11 7 9 8 1 8 3 1",
  "11 1 2 11 7 1 7 5 1",
  "0 8 3 1 2 7 1 7 5 7 2 11",
  "9 7 5 9 2 7 9 0 2 2 11 7",
  "7 5 2 7 2 11 5 9 2 3 2 8 9 8 2",
  "2 5 10 2 3 5 3 7 5",
  "8 2 0 8 5 2 8 7 5 10 2 5",
  "9 0 1 5 10 3 5 3 7 3 10 2",
  "9 8 2 9 2 1 8 7 2 10 2 5 7 5 2",
  "1 3 5 3 7 5",
  "0 8 7 0 7 1 1 7 5",
  "9 0 3 9 3 5 5 3 7",
  "9 8 7 5 9 7",
  "5 8 4 5 10 8 10 11 8",
  "5 0 4 5 11 0 5 10 11 11 3 0",
  "0 1 9 8 4 10 8 10 11 10 4 5",
  "10 11 4 10 4 5 11 3 4 9 4 1 3 1 4",
  "2 5 1 2 8 5 2 11 8 4 5 8",
  "0 4 11 0 11 3 4 5 11 2 11 1 5 1 11",
  "0 2 5 0 5 9 2 11 5 4 5 8 11 8 5",
  "9 4 5 2 11 3",
  "2 5 10 3 5 2 3 4 5 3 8 4",
  "5 10 2 5 2 4 4 2 0",
  "3 10 2 3 5 10 3 8 5 4 5 8 0 1 9",
  "5 10 2 5 2 4 1 9 2 9 4 2",
  "8 4 5 8 5 3 3 5 1",
  "0 4 5 1 0 5",
  "8 4 5 8 5 3 9 0 5 0 3 5",
  "9 4 5",
  "4 11 7 4 9 11 9 10 11",
  "0 8 3 4 9 7 9 11 7 9 10 11",
  "1 10 11 1 11 4 1 4 0 7 4 11",
  "3 1 4 3 4 8 1 10 4 7 4 11 10 11 4",
  "4 11 7 9 11 4 9 2 11 9 1 2",
  "9 7 4 9 11 7 9 1 11 2 11 1 0 8 3",
  "11 7 4 11 4 2 2 4 0",
  "11 7 4 11 4 2 8 3 4 3 2 4",
  "2 9 10 2 7 9 2 3 7 7 4 9",
  "9 10 7 9 7 4 10 2 7 8 7 0 2 0 7",
  "3 7 10 3 10 2 7 4 10 1 10 0 4 0 10",
  "1 10 2 8 7 4",
  "4 9 1 4 1 7 7 1 3",
  "4 9 1 4 1 7 0 8 1 8 7 1",
  "4 0 3 7 4 3",
  "4 8 7",
  "9 10 8 10 11 8",
  "3 0 9 3 9 11 11 9 10",
  "0 1 10 0 10 8 8 10 11",
  "3 1 10 11 3 10",
  "1 2 11 1 11 9 9 11 8",
  "3 0 9 3 9 11 1 2 9 2 11 9",
  "0 2 11 8 0 11",
  "3 2 11",
  "2 3 8 2 8 10 10 8 9",
  "9 10 2 0 9 2",
  "2 3 8 2 8 10 0 1 8 1 10 8",
  "1 10 2",
  "1 3 8 9 1 8",
  "0 9 1",
  "0 3 8",
  "",
].join("\n");

export const TRI_TABLE: Int8Array = (() => {
  const table = new Int8Array(256 * 16).fill(-1);
  const lines = TRI_TABLE_SOURCE.split("\n");
  if (lines.length !== 256) {
    throw new Error(`marching cubes table has ${lines.length} rows, not 256`);
  }
  for (let pattern = 0; pattern < 256; pattern++) {
    const edges = (lines[pattern] as string)
      .split(" ")
      .filter((token) => token.length > 0)
      .map(Number);
    if (edges.length % 3 !== 0) {
      throw new Error(`case ${pattern} has a partial triangle`);
    }
    for (const edge of edges) {
      if (!Number.isInteger(edge) || edge < 0 || edge > 11) {
        throw new Error(`case ${pattern} names edge ${edge}`);
      }
      if (((EDGE_MASK[pattern] as number) & (1 << edge)) === 0) {
        throw new Error(`case ${pattern} uses an edge the surface does not cut`);
      }
    }
    for (let i = 0; i < edges.length; i++) {
      table[pattern * 16 + i] = edges[i] as number;
    }
  }
  return table;
})();

export interface MarchingCubesResult {
  positions: Float32Array;
  normals: Float32Array;
  colours: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

export interface MarchingCubesOptions {
  /** Number of samples along each axis. */
  resolution: number;
  /** Signed distance, channel-major `[z][y][x]`, negative inside. */
  field: Float32Array;
  /** Colour sampler in world space, returning `[r, g, b]` in 0..1. */
  colourAt?: (x: number, y: number, z: number) => readonly [number, number, number];
}

const SAMPLE_ZERO = 1e-6;

const edgeKey = (
  axis: number,
  x: number,
  y: number,
  z: number,
  grid: number,
  cells: number,
): number =>
  axis === 0
    ? (z * grid + y) * cells + x
    : axis === 1
      ? (z * grid + x) * cells + y
      : (y * grid + x) * cells + z;

/** Trilinear sample of a scalar grid in grid coordinates, with edge clamping. */
const sampleGrid = (
  values: Float32Array,
  n: number,
  x: number,
  y: number,
  z: number,
): number => {
  const x0 = Math.min(n - 2, Math.max(0, Math.floor(x)));
  const y0 = Math.min(n - 2, Math.max(0, Math.floor(y)));
  const z0 = Math.min(n - 2, Math.max(0, Math.floor(z)));
  const fx = Math.min(1, Math.max(0, x - x0));
  const fy = Math.min(1, Math.max(0, y - y0));
  const fz = Math.min(1, Math.max(0, z - z0));
  const at = (ix: number, iy: number, iz: number): number =>
    values[(iz * n + iy) * n + ix] as number;
  const c00 = at(x0, y0, z0) * (1 - fx) + at(x0 + 1, y0, z0) * fx;
  const c10 = at(x0, y0 + 1, z0) * (1 - fx) + at(x0 + 1, y0 + 1, z0) * fx;
  const c01 = at(x0, y0, z0 + 1) * (1 - fx) + at(x0 + 1, y0, z0 + 1) * fx;
  const c11 =
    at(x0, y0 + 1, z0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1, z0 + 1) * fx;
  const c0 = c00 * (1 - fy) + c10 * fy;
  const c1 = c01 * (1 - fy) + c11 * fy;
  return c0 * (1 - fz) + c1 * fz;
};

/** SDF gradient in grid units, then normalized. */
const normalAt = (
  field: Float32Array,
  n: number,
  x: number,
  y: number,
  z: number,
  scale: number,
): [number, number, number] => {
  const step = 0.5;
  const gx =
    sampleGrid(field, n, x + step, y, z) -
    sampleGrid(field, n, x - step, y, z);
  const gy =
    sampleGrid(field, n, x, y + step, z) -
    sampleGrid(field, n, x, y - step, z);
  const gz =
    sampleGrid(field, n, x, y, z + step) -
    sampleGrid(field, n, x, y, z - step);
  const length = Math.hypot(gx, gy, gz) || 1;
  // The gradient points from inside to outside, which is the outward normal.
  return [(gx / length) * scale, (gy / length) * scale, (gz / length) * scale];
};

/**
 * Meshes an `n³` SDF grid into triangles.
 *
 * The field is sampled at `n` points per axis, so there are `n - 1` cells and
 * `n - 1` edges along each axis. World coordinates span `[-1, 1]`.
 */
export const marchingCubes = (
  options: MarchingCubesOptions,
): MarchingCubesResult => {
  const n = options.resolution;
  const cells = n - 1;
  const field = options.field;
  if (field.length !== n * n * n) {
    throw new Error(`field has ${field.length} samples, expected ${n ** 3}`);
  }

  // One vertex index per grid edge, per axis.
  const slots = n * n * cells;
  const edgeX = new Int32Array(slots).fill(-1);
  const edgeY = new Int32Array(slots).fill(-1);
  const edgeZ = new Int32Array(slots).fill(-1);

  const maxVertices = n * n * n * 3;
  let positions = new Float32Array(maxVertices * 3);
  let normals = new Float32Array(maxVertices * 3);
  let colours = new Float32Array(maxVertices * 3);
  let indices = new Uint32Array(maxVertices * 6);
  let vertexCount = 0;
  let indexCount = 0;

  const growVertices = (): void => {
    if ((vertexCount + 1) * 3 <= positions.length) return;
    const next = positions.length * 2;
    const p = new Float32Array(next);
    p.set(positions);
    positions = p;
    const nn = new Float32Array(next);
    nn.set(normals);
    normals = nn;
    const c = new Float32Array(next);
    c.set(colours);
    colours = c;
  };
  const growIndices = (): void => {
    if (indexCount + 6 <= indices.length) return;
    const next = indices.length * 2;
    const i = new Uint32Array(next);
    i.set(indices);
    indices = i;
  };

  const step = 2 / (n - 1);
  const corner = new Float32Array(8);
  const vertices = new Int32Array(12);

  const addVertex = (
    gx: number,
    gy: number,
    gz: number,
    colour: readonly [number, number, number],
  ): number => {
    growVertices();
    const index = vertexCount++;
    const wx = -1 + gx * step;
    const wy = -1 + gy * step;
    const wz = -1 + gz * step;
    positions[index * 3] = wx;
    positions[index * 3 + 1] = wy;
    positions[index * 3 + 2] = wz;
    const normal = normalAt(field, n, gx, gy, gz, 1);
    normals[index * 3] = normal[0];
    normals[index * 3 + 1] = normal[1];
    normals[index * 3 + 2] = normal[2];
    colours[index * 3] = colour[0];
    colours[index * 3 + 1] = colour[1];
    colours[index * 3 + 2] = colour[2];
    return index;
  };

  const colourAtGrid = (
    gx: number,
    gy: number,
    gz: number,
  ): readonly [number, number, number] => {
    if (options.colourAt === undefined) return [1, 0.78, 0.55];
    return options.colourAt(-1 + gx * step, -1 + gy * step, -1 + gz * step);
  };

  for (let cz = 0; cz < cells; cz++) {
    for (let cy = 0; cy < cells; cy++) {
      const row = (cz * n + cy) * n;
      for (let cx = 0; cx < cells; cx++) {
        const base = row + cx;
        const v0 = field[base] as number;
        const v1 = field[base + 1] as number;
        const v2 = field[base + n + 1] as number;
        const v3 = field[base + n] as number;
        const v4 = field[base + n * n] as number;
        const v5 = field[base + n * n + 1] as number;
        const v6 = field[base + n * n + n + 1] as number;
        const v7 = field[base + n * n + n] as number;
        corner[0] = v0;
        corner[1] = v1;
        corner[2] = v2;
        corner[3] = v3;
        corner[4] = v4;
        corner[5] = v5;
        corner[6] = v6;
        corner[7] = v7;
        let pattern = 0;
        if (v0 < 0) pattern |= 1;
        if (v1 < 0) pattern |= 2;
        if (v2 < 0) pattern |= 4;
        if (v3 < 0) pattern |= 8;
        if (v4 < 0) pattern |= 16;
        if (v5 < 0) pattern |= 32;
        if (v6 < 0) pattern |= 64;
        if (v7 < 0) pattern |= 128;
        if (pattern === 0 || pattern === 255) continue;

        const mask = EDGE_MASK[pattern] as number;
        for (let edge = 0; edge < 12; edge++) {
          if ((mask & (1 << edge)) === 0) {
            vertices[edge] = -1;
            continue;
          }
          const [a, b] = EDGE_CORNERS[edge] as readonly [number, number];
          const ca = CORNER_OFFSETS[a] as readonly [number, number, number];
          const cb = CORNER_OFFSETS[b] as readonly [number, number, number];
          const va = corner[a] as number;
          const vb = corner[b] as number;
          const t = va / (va - vb);
          const ex = cx + ca[0];
          const ey = cy + ca[1];
          const ez = cz + ca[2];
          const axis = edgeAxis(edge);
          const slotIndex = edgeKey(axis, ex, ey, ez, n, cells);
          const slot = axis === 0 ? edgeX : axis === 1 ? edgeY : edgeZ;
          let index = slot[slotIndex] as number;
          if (index < 0) {
            const gx = cx + ca[0] + t * (cb[0] - ca[0]);
            const gy = cy + ca[1] + t * (cb[1] - ca[1]);
            const gz = cz + ca[2] + t * (cb[2] - ca[2]);
            index = addVertex(gx, gy, gz, colourAtGrid(gx, gy, gz));
            slot[slotIndex] = index;
          }
          vertices[edge] = index;
        }

        const table = pattern * 16;
        for (let i = 0; (TRI_TABLE[table + i] as number) !== -1; i += 3) {
          const a = vertices[TRI_TABLE[table + i] as number] as number;
          const b = vertices[TRI_TABLE[table + i + 1] as number] as number;
          const c = vertices[TRI_TABLE[table + i + 2] as number] as number;
          if (a === b || b === c || a === c) continue;
          growIndices();
          // Reverse the published winding: this family of fields is negative
          // inside, and the table is written for positive-inside fields.
          indices[indexCount++] = a;
          indices[indexCount++] = c;
          indices[indexCount++] = b;
        }
      }
    }
  }

  void SAMPLE_ZERO;
  return {
    positions: positions.slice(0, vertexCount * 3),
    normals: normals.slice(0, vertexCount * 3),
    colours: colours.slice(0, vertexCount * 3),
    indices: indices.slice(0, indexCount),
    vertexCount,
    triangleCount: indexCount / 3,
  };
};

/**
 * Drops tiny disconnected islands. A linear latent model can leave a few
 * floating shards near the zero level set; without this they look like flecks
 * of dust around the cat.
 */
export const keepLargeComponents = (
  mesh: MarchingCubesResult,
): MarchingCubesResult => {
  const count = mesh.vertexCount;
  if (count === 0) return mesh;

  const parent = new Int32Array(count);
  for (let i = 0; i < count; i++) parent[i] = i;
  const find = (start: number): number => {
    let root = start;
    while (parent[root] !== root) root = parent[root] as number;
    let cursor = start;
    while (parent[cursor] !== cursor) {
      const next = parent[cursor] as number;
      parent[cursor] = root;
      cursor = next;
    }
    return root;
  };
  const union = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let i = 0; i < mesh.indices.length; i += 3) {
    union(mesh.indices[i] as number, mesh.indices[i + 1] as number);
    union(mesh.indices[i + 1] as number, mesh.indices[i + 2] as number);
  }

  const rootTriangles = new Map<number, number>();
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const root = find(mesh.indices[i] as number);
    rootTriangles.set(root, (rootTriangles.get(root) ?? 0) + 1);
  }
  let largest = 1;
  for (const triangles of rootTriangles.values()) {
    if (triangles > largest) largest = triangles;
  }
  const threshold = Math.max(8, Math.floor(largest * 0.3));
  const keep = new Set<number>();
  for (const [root, triangles] of rootTriangles) {
    if (triangles >= threshold) keep.add(root);
  }
  if (keep.size === 0) return mesh;

  const remap = new Int32Array(count).fill(-1);
  const nextPositions: number[] = [];
  const nextNormals: number[] = [];
  const nextColours: number[] = [];
  const nextIndices: number[] = [];
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = mesh.indices[i] as number;
    if (!keep.has(find(a))) continue;
    for (let corner = 0; corner < 3; corner++) {
      const vertex = mesh.indices[i + corner] as number;
      let mapped = remap[vertex] as number;
      if (mapped < 0) {
        mapped = nextPositions.length / 3;
        remap[vertex] = mapped;
        nextPositions.push(
          mesh.positions[vertex * 3] as number,
          mesh.positions[vertex * 3 + 1] as number,
          mesh.positions[vertex * 3 + 2] as number,
        );
        nextNormals.push(
          mesh.normals[vertex * 3] as number,
          mesh.normals[vertex * 3 + 1] as number,
          mesh.normals[vertex * 3 + 2] as number,
        );
        nextColours.push(
          mesh.colours[vertex * 3] as number,
          mesh.colours[vertex * 3 + 1] as number,
          mesh.colours[vertex * 3 + 2] as number,
        );
      }
      nextIndices.push(mapped);
    }
  }

  return {
    positions: Float32Array.from(nextPositions),
    normals: Float32Array.from(nextNormals),
    colours: Float32Array.from(nextColours),
    indices: Uint32Array.from(nextIndices),
    vertexCount: nextPositions.length / 3,
    triangleCount: nextIndices.length / 3,
  };
};
