#!/usr/bin/env python3
"""Render a few teacher density grids as shaded isosurfaces (for inspection)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage
from skimage import measure


def load_sigma(path: Path, count: int) -> np.ndarray:
    if path.is_dir():
        files = sorted(path.glob("shard_*.npz"))[:1]
        archive = np.load(files[0])
    else:
        archive = np.load(path)
    return archive["sigma"][:count].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--level", type=float, default=18.0)
    parser.add_argument("--smooth", type=float, default=1.0)
    parser.add_argument("--zmax", type=int, default=64,
                        help="crop depth at this index to remove background")
    args = parser.parse_args()

    sigma = load_sigma(args.data, args.count)
    count = len(sigma)
    views = [(18, -60), (18, 30), (18, 120), (70, -60)]
    figure = plt.figure(figsize=(4 * len(views), 4 * count))
    light = np.array([0.4, 0.6, 0.7])
    light = light / np.linalg.norm(light)

    for row in range(count):
        density = sigma[row][..., : args.zmax]
        if args.smooth > 0:
            density = ndimage.gaussian_filter(density, args.smooth)
        level = min(args.level, float(density.max()) - 1e-2)
        if level <= float(density.min()):
            continue
        vertices, faces, normals, _ = measure.marching_cubes(density, level)
        vertices = vertices - np.array(density.shape) / 2.0
        triangles = vertices[faces]
        # Face normals and simple Lambert shading.
        edge1 = triangles[:, 1] - triangles[:, 0]
        edge2 = triangles[:, 2] - triangles[:, 0]
        face_normals = np.cross(edge1, edge2)
        length = np.linalg.norm(face_normals, axis=1, keepdims=True) + 1e-9
        face_normals /= length
        shade = 0.35 + 0.65 * np.abs(face_normals @ light)
        base = np.array([0.86, 0.58, 0.32])
        colors = np.clip(shade[:, None] * base[None, :], 0, 1)
        for column, (elev, azim) in enumerate(views):
            axis = figure.add_subplot(count, len(views), row * len(views) + column + 1,
                                      projection="3d")
            collection = Poly3DCollection(
                triangles, facecolors=colors, edgecolors="none", linewidths=0
            )
            axis.add_collection3d(collection)
            radius = 30
            axis.set_xlim(-radius, radius)
            axis.set_ylim(-radius, radius)
            axis.set_zlim(-radius, radius)
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev=elev, azim=azim)
            axis.set_axis_off()
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=140)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
