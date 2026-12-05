#!/usr/bin/env python3
"""Turn raw EG3D teacher density shards into solid 64^3 SDFs.

Each teacher sample is a 64^3 density grid.  EG3D's density is a thin surface
shell, so we threshold it, fill each axis between the first and last occupied
voxel (a visual hull), and compute a truncated signed distance field.  The
result is the same layout the cat PCA pipeline already uses: negative inside,
positive outside, clipped to [-1, 1].
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage


def fill_axis(occupancy: np.ndarray, axis: int) -> np.ndarray:
    moved = np.moveaxis(occupancy, axis, -1)
    shape = moved.shape
    flat = moved.reshape(-1, shape[-1])
    present = flat.any(axis=1)
    first = flat.argmax(axis=1)
    last = shape[-1] - 1 - flat[:, ::-1].argmax(axis=1)
    index = np.arange(shape[-1])[None, :]
    filled = (
        (index >= first[:, None])
        & (index <= last[:, None])
        & present[:, None]
    )
    return np.moveaxis(filled.reshape(shape), -1, axis)


def visual_hull(occupancy: np.ndarray) -> np.ndarray:
    return (
        fill_axis(occupancy, 0)
        & fill_axis(occupancy, 1)
        & fill_axis(occupancy, 2)
    )


def signed_distance(solid: np.ndarray, scale: float) -> np.ndarray:
    outside = ndimage.distance_transform_edt(~solid)
    inside = ndimage.distance_transform_edt(solid)
    sdf = np.where(solid, -inside, outside) / scale
    return np.clip(sdf, -1.0, 1.0).astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="directory of shard_*.npz files or one npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", type=float, default=18.0)
    parser.add_argument("--smooth", type=float, default=1.0,
                        help="Gaussian sigma applied to density before thresholding")
    parser.add_argument("--scale", type=float, default=8.0,
                        help="voxel distance that maps to -1 inside")
    args = parser.parse_args()

    if args.data.is_dir():
        files = sorted(args.data.glob("shard_*.npz"))
        if not files:
            raise SystemExit(f"no shards in {args.data}")
        parts = [np.load(file) for file in files]
        sigma = np.concatenate([part["sigma"] for part in parts])
        z = np.concatenate([part["z"] for part in parts])
        w = np.concatenate([part["w"] for part in parts])
        seeds = np.concatenate([part["seeds"] for part in parts])
    else:
        archive = np.load(args.data)
        sigma = archive["sigma"]
        z = archive["z"]
        w = archive["w"]
        seeds = archive["seeds"] if "seeds" in archive else np.arange(len(sigma))

    print(f"{len(sigma)} shapes, level {args.level}, scale {args.scale}", flush=True)
    sdf = np.empty(sigma.shape, dtype=np.float16)
    for index in range(len(sigma)):
        density = sigma[index].astype(np.float32)
        if args.smooth > 0:
            density = ndimage.gaussian_filter(density, args.smooth)
        solid = visual_hull(density > args.level)
        sdf[index] = signed_distance(solid, args.scale)
        if index % 32 == 0 or index == len(sigma) - 1:
            print(
                f"{index + 1}/{len(sigma)} inside {float((sdf[index] < 0).mean()):.4f}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, sdf=sdf, z=z, w=w, seeds=seeds)
    print(
        f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB), "
        f"volume {float((sdf < 0).mean()):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
