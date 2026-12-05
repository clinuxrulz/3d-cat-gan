"""Turn a folder of GLB cats into signed-distance/colour training volumes.

For every model we normalise it into the cube `[-1, 1]^3`, sample its surface
densely enough to close a 64³ voxel shell, fill the shell, and measure the
Euclidean distance to that shell. The result is a 64³ signed distance field in
`[-1, 1]` (negative inside) plus a 32³ RGB field sampled from the nearest
surface point.

Usage:
    python training/prepare_data.py \
        --glb-dir .scratch/cats \
        --out data/cats64.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb import triangles  # noqa: E402

try:
    from scipy.spatial import cKDTree

    HAVE_SCIPY = True
except ImportError:  # Termux's Python often has no scipy wheel.
    HAVE_SCIPY = False

SDF_RANGE = 0.30
PALETTE = np.array(
    [
        [0.92, 0.55, 0.24],
        [0.56, 0.55, 0.56],
        [0.36, 0.25, 0.17],
        [0.95, 0.82, 0.63],
        [0.19, 0.18, 0.19],
        [0.78, 0.42, 0.24],
        [0.73, 0.68, 0.62],
        [0.86, 0.65, 0.38],
    ],
    dtype=np.float64,
)


def barycentric_grid(n: int) -> np.ndarray:
    coordinates = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            coordinates.append((i / n, j / n, k / n))
    return np.asarray(coordinates, dtype=np.float64)


def sample_surface(
    tris: np.ndarray, colours: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified barycentric samples, so no triangle becomes a hole."""

    edges = np.stack(
        [
            np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1),
            np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1),
            np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1),
        ],
        axis=1,
    )
    longest = edges.max(axis=1)
    subdivisions = np.maximum(1, np.ceil(longest / step).astype(np.int64))
    subdivisions = np.minimum(subdivisions, 48)

    point_batches: list[np.ndarray] = []
    colour_batches: list[np.ndarray] = []
    for n in np.unique(subdivisions):
        mask = subdivisions == n
        selected = tris[mask]
        bary = barycentric_grid(int(n))
        # selected is (triangle, vertex, coordinate). Contract the barycentric
        # weights with the *vertex* axis; the old "kj,tij->tki" contracted the
        # coordinate axis and produced garbage points (and the body-diagonal
        # spike in every SDF).
        points = np.einsum("kv,tvc->tkc", bary, selected)
        point_batches.append(points.reshape(-1, 3))
        colour_batches.append(np.repeat(colours[mask], len(bary), axis=0))
    return np.concatenate(point_batches, axis=0), np.concatenate(colour_batches, axis=0)


def normalise(tris: np.ndarray) -> np.ndarray:
    low = tris.reshape(-1, 3).min(axis=0)
    high = tris.reshape(-1, 3).max(axis=0)
    centre = (low + high) * 0.5
    extent = float((high - low).max())
    if extent < 1e-8:
        raise ValueError("mesh has no extent")
    return (tris - centre) / extent * 1.7


def palette_for(identifier: str) -> np.ndarray:
    digest = 0
    for char in identifier:
        digest = (digest * 131 + ord(char)) & 0xFFFFFFFF
    return PALETTE[digest % len(PALETTE)]


def inside_by_rays(tris: np.ndarray, resolution: int) -> np.ndarray:
    """Inside/outside from triangle-ray parity along +x.

    Filling a voxel shell is fragile on game assets with small cracks; ray
    parity only needs the mesh to be *mostly* closed and is far more forgiving.
    """

    spacing = 2.0 / resolution
    centres = (np.arange(resolution) + 0.5) * spacing - 1.0
    # Nudge rays off shared triangle edges so an edge hit cannot be counted
    # twice. The offset is far below one voxel.
    ray_y = centres + spacing * 1e-3
    ray_z = centres - spacing * 1e-3
    parity = np.zeros((resolution, resolution, resolution), dtype=np.uint8)

    for triangle in tris:
        v0, v1, v2 = triangle
        edge1 = v1 - v0
        edge2 = v2 - v0
        denominator = edge1[1] * edge2[2] - edge1[2] * edge2[1]
        if abs(denominator) < 1e-12:
            continue

        y_min = min(v0[1], v1[1], v2[1])
        y_max = max(v0[1], v1[1], v2[1])
        z_min = min(v0[2], v1[2], v2[2])
        z_max = max(v0[2], v1[2], v2[2])
        y_lo = max(0, int(np.floor((y_min + 1.0) * resolution * 0.5)) - 1)
        y_hi = min(resolution - 1, int(np.ceil((y_max + 1.0) * resolution * 0.5)) + 1)
        z_lo = max(0, int(np.floor((z_min + 1.0) * resolution * 0.5)) - 1)
        z_hi = min(resolution - 1, int(np.ceil((z_max + 1.0) * resolution * 0.5)) + 1)
        if y_lo > y_hi or z_lo > z_hi:
            continue

        grid_y, grid_z = np.meshgrid(
            ray_y[y_lo : y_hi + 1], ray_z[z_lo : z_hi + 1], indexing="ij"
        )
        py = grid_y - v0[1]
        pz = grid_z - v0[2]
        u = (py * edge2[2] - pz * edge2[1]) / denominator
        v = (edge1[1] * pz - edge1[2] * py) / denominator
        mask = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        if not mask.any():
            continue

        x_intersection = v0[0] + u * edge1[0] + v * edge2[0]
        y_indices, z_indices = np.nonzero(mask)
        y_indices = y_indices + y_lo
        z_indices = z_indices + z_lo
        counts = np.searchsorted(centres, x_intersection[mask])
        total = int(counts.sum())
        if total == 0:
            continue
        starts = np.repeat(np.cumsum(counts) - counts, counts)
        x_indices = np.arange(total) - starts
        np.add.at(
            parity,
            (
                x_indices,
                np.repeat(y_indices, counts),
                np.repeat(z_indices, counts),
            ),
            1,
        )

    return (parity % 2).astype(bool)


def distance_numpy(surface: np.ndarray, spacing: float) -> np.ndarray:
    """Exact Euclidean distance to the surface mask, without scipy."""

    n = surface.shape[0]
    grid = np.where(surface, 0.0, 1e12).astype(np.float32)
    indices = np.arange(n, dtype=np.float32)

    def along(values: np.ndarray, axis: int) -> np.ndarray:
        moved = np.moveaxis(values, axis, -1)
        shape = moved.shape
        lines = moved.reshape(-1, n)
        output = np.empty_like(lines)
        chunk = 512
        for start in range(0, len(lines), chunk):
            part = lines[start : start + chunk]
            output[start : start + chunk] = np.min(
                part[:, None, :] + (indices[:, None] - indices[None, :]) ** 2,
                axis=2,
            )
        return np.moveaxis(output.reshape(shape), -1, axis)

    grid = along(grid, 0)
    grid = along(grid, 1)
    grid = along(grid, 2)
    return np.sqrt(np.maximum(grid, 0.0)) * spacing


def colours_numpy(
    points: np.ndarray, point_colours: np.ndarray, resolution: int
) -> np.ndarray:
    """Nearest-surface colour via a small voxel splat plus BFS propagation."""

    indices = np.floor((points + 1.0) * (resolution * 0.5)).astype(np.int64)
    np.clip(indices, 0, resolution - 1, out=indices)
    sums = np.zeros((resolution, resolution, resolution, 3), dtype=np.float64)
    counts = np.zeros((resolution, resolution, resolution), dtype=np.float64)
    np.add.at(sums, (indices[:, 0], indices[:, 1], indices[:, 2]), point_colours)
    np.add.at(counts, (indices[:, 0], indices[:, 1], indices[:, 2]), 1.0)

    volume = np.zeros_like(sums)
    known = counts > 0
    volume[known] = sums[known] / counts[known][:, None]

    queue: deque[tuple[int, int, int]] = deque(
        map(tuple, np.argwhere(known).tolist())  # type: ignore[arg-type]
    )
    while queue:
        x, y, z = queue.popleft()
        colour = volume[x, y, z]
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < resolution and 0 <= ny < resolution and 0 <= nz < resolution:
                if not known[nx, ny, nz]:
                    known[nx, ny, nz] = True
                    volume[nx, ny, nz] = colour
                    queue.append((nx, ny, nz))

    return volume.transpose(2, 1, 0, 3)


def build_volume(
    tris: np.ndarray,
    per_triangle_colour: np.ndarray,
    identifier: str,
    resolution: int,
    colour_resolution: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    tris = normalise(tris)
    spacing = 2.0 / resolution
    points, point_colours = sample_surface(tris, per_triangle_colour, spacing * 0.55)

    if len(points) == 0:
        raise ValueError("no surface samples")

    grid_index = np.floor((points + 1.0) * (resolution * 0.5)).astype(np.int64)
    np.clip(grid_index, 0, resolution - 1, out=grid_index)
    surface = np.zeros((resolution, resolution, resolution), dtype=bool)
    surface[grid_index[:, 0], grid_index[:, 1], grid_index[:, 2]] = True

    filled = inside_by_rays(tris, resolution)
    inside_fraction = float(filled.mean())
    if not (0.003 < inside_fraction < 0.65):
        raise ValueError(f"implausible interior fraction {inside_fraction:.3f}")

    distance = distance_numpy(surface, spacing)
    # Sampled surface voxels have distance 0, so the sign of the field is
    # undefined there.  That matters for thin meshes (leaves, reliefs, thin
    # statues) whose whole interior is within one voxel of the surface: they
    # would be stored as 0 and count as empty.  Give every voxel a half-voxel
    # minimum distance so `sdf < 0` matches the ray-parity interior exactly.
    distance = np.maximum(distance, spacing * 0.5)
    signed = np.where(filled, -distance, distance)
    signed = np.clip(signed / SDF_RANGE, -1.0, 1.0)

    # Cat models from Poly Pizza often ship without a material colour. Give
    # those a deterministic tabby-ish palette instead of training on white.
    # Objaverse GLBs usually put their colour in a baseColorTexture, which the
    # tiny GLB reader deliberately does not decode; those arrive as one flat
    # default grey, so treat a completely flat field the same way.
    mean_colour = point_colours.mean(axis=0)
    flat_colour = float(np.ptp(point_colours, axis=0).max()) < 1e-6
    if mean_colour.max() > 0.92 or mean_colour.max() < 0.08 or flat_colour:
        point_colours = np.tile(palette_for(identifier), (len(point_colours), 1))

    if HAVE_SCIPY:
        axes = (np.arange(colour_resolution) + 0.5) / colour_resolution * 2.0 - 1.0
        grid_x, grid_y, grid_z = np.meshgrid(axes, axes, axes, indexing="ij")
        query = np.stack([grid_x, grid_y, grid_z], axis=-1).reshape(-1, 3)
        tree = cKDTree(points)
        _, nearest = tree.query(query, workers=-1)
        colour_xyz = point_colours[nearest].reshape(
            colour_resolution, colour_resolution, colour_resolution, 3
        )
        # The renderer wants [z][y][x][channel].
        colour = colour_xyz.transpose(2, 1, 0, 3)
    else:
        colour = colours_numpy(points, point_colours, colour_resolution)
    colour = np.clip(colour, 0.0, 1.0)
    colour_u8 = np.round(colour * 255.0).astype(np.uint8)

    # The mesher wants [z][y][x].
    sdf = signed.transpose(2, 1, 0).astype(np.float16)
    info = {
        "inside_fraction": inside_fraction,
        "surface_samples": int(len(points)),
        "mean_colour": [round(float(v), 3) for v in point_colours.mean(axis=0)],
    }
    return sdf, colour_u8, info


def ensure_models(metadata: list[dict], glb_dir: Path) -> None:
    glb_dir.mkdir(parents=True, exist_ok=True)
    for entry in metadata:
        path = glb_dir / f"{entry['id']}.glb"
        if path.exists() and path.stat().st_size > 0:
            continue
        print(f"downloading {entry['id']}…")
        urllib.request.urlretrieve(entry["glb"], path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--models", type=Path, default=root / "training" / "cat_models.json"
    )
    parser.add_argument("--glb-dir", type=Path, default=root / ".scratch" / "cats")
    parser.add_argument("--out", type=Path, default=root / "data" / "cats64.npz")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--colour-resolution", type=int, default=32)
    parser.add_argument("--max-models", type=int, default=0)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    metadata = json.loads(args.models.read_text())
    if args.max_models > 0:
        metadata = metadata[: args.max_models]
    if not args.no_download:
        ensure_models(metadata, args.glb_dir)

    sdfs: list[np.ndarray] = []
    colours: list[np.ndarray] = []
    kept: list[dict] = []
    for entry in metadata:
        path = args.glb_dir / f"{entry['id']}.glb"
        if not path.exists():
            print(f"skip {entry['id']}: missing file")
            continue
        try:
            tris, tri_colours = triangles(path)
            if len(tris) == 0:
                raise ValueError("no triangles")
            sdf, colour, info = build_volume(
                tris,
                tri_colours,
                entry["id"],
                args.resolution,
                args.colour_resolution,
            )
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"skip {entry['id']}: {error}")
            continue
        sdfs.append(sdf)
        colours.append(colour)
        kept.append({**entry, **info})
        print(
            f"kept {entry['id']}: {len(tris)} tris, "
            f"inside {info['inside_fraction']:.3f}, "
            f"colour {info['mean_colour']}"
        )

    if not sdfs:
        raise SystemExit("no models were usable")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        sdf=np.stack(sdfs),
        colour=np.stack(colours),
        ids=np.array([entry["id"] for entry in kept]),
        meta=np.array(json.dumps(kept)),
    )
    print(f"wrote {args.out} with {len(sdfs)} models")


if __name__ == "__main__":
    main()
