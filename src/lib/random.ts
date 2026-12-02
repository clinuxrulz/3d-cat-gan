/** Small, deterministic PRNG so a seed always grows the same cat. */
export const mulberry32 = (seed: number): (() => number) => {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/** Standard normal samples from a uniform generator, Box–Muller. */
export const gaussian = (random: () => number): number => {
  let u = 0;
  let v = 0;
  while (u === 0) u = random();
  while (v === 0) v = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};

export const latentFromSeed = (seed: number, size: number): Float32Array => {
  const random = mulberry32(seed);
  const z = new Float32Array(size);
  for (let i = 0; i < size; i++) z[i] = gaussian(random);
  return z;
};

export const clamp = (value: number, low: number, high: number): number =>
  Math.min(high, Math.max(low, value));
