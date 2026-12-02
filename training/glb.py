"""Minimal GLB reader for the cat dataset.

The training machine only needs positions, indices, node transforms and a
per-triangle colour. Pulling in trimesh for that would add a large dependency
to the Colab image, so this module reads the two GLB chunks directly.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

COMPONENT_TYPES = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
COMPONENT_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def load_glb(path: str | Path) -> tuple[dict, bytes]:
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path} is not a GLB file")
    if version != 2:
        raise ValueError(f"{path} uses GLB version {version}, expected 2")
    offset = 12
    document: dict | None = None
    binary = b""
    while offset < min(length, len(data)):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_length]
        offset += chunk_length
        if chunk_type == 0x4E4F534A:
            document = json.loads(chunk.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            binary = chunk
    if document is None:
        raise ValueError(f"{path} has no JSON chunk")
    return document, binary


def accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    spec = document["accessors"][index]
    view = document["bufferViews"][spec["bufferView"]]
    components = COMPONENT_COUNTS[spec["type"]]
    fmt, size = COMPONENT_TYPES[spec["componentType"]]
    count = spec["count"]
    start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
    stride = view.get("byteStride", components * size)
    dtype = np.dtype(fmt)
    if stride == components * size:
        values = np.frombuffer(
            binary, dtype=dtype, count=count * components, offset=start
        ).reshape(count, components).copy()
    else:
        values = np.empty((count, components), dtype=dtype)
        for i in range(count):
            values[i] = np.frombuffer(
                binary,
                dtype=dtype,
                count=components,
                offset=start + i * stride,
            )
    if spec.get("normalized") and fmt != "f":
        info = np.iinfo(dtype)
        values = values.astype(np.float64) / max(abs(info.min), info.max)
    return values


def quaternion_matrix(quaternion: list[float]) -> np.ndarray:
    x, y, z, w = quaternion
    length = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / length, y / length, z / length, w / length
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w, 0],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w, 0],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    translation = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    scale = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    rotation = quaternion_matrix(node.get("rotation", [0, 0, 0, 1]))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation[:3, :3] * scale
    matrix[:3, 3] = translation
    return matrix


def _material_colour(material: dict) -> np.ndarray:
    pbr = material.get("pbrMetallicRoughness", {})
    if "baseColorFactor" in pbr:
        return np.array(pbr["baseColorFactor"][:3], dtype=np.float64)
    extensions = material.get("extensions", {})
    if "KHR_materials_pbrSpecularGlossiness" in extensions:
        factor = extensions["KHR_materials_pbrSpecularGlossiness"].get(
            "diffuseFactor", [0.7, 0.7, 0.7, 1.0]
        )
        return np.array(factor[:3], dtype=np.float64)
    return np.array([0.72, 0.7, 0.68], dtype=np.float64)


def triangles(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(triangles, colours)` with triangles shaped `(n, 3, 3)`."""

    document, binary = load_glb(path)
    nodes = document.get("nodes", [])
    meshes = document.get("meshes", [])
    materials = document.get("materials", [])

    triangle_batches: list[np.ndarray] = []
    colour_batches: list[np.ndarray] = []

    def walk(index: int, parent: np.ndarray) -> None:
        node = nodes[index]
        matrix = parent @ node_matrix(node)
        mesh_index = node.get("mesh")
        if mesh_index is not None:
            for primitive in meshes[mesh_index].get("primitives", []):
                attributes = primitive.get("attributes", {})
                if "POSITION" not in attributes:
                    continue
                positions = accessor(document, binary, attributes["POSITION"]).astype(
                    np.float64
                )
                if "indices" in primitive:
                    indices = (
                        accessor(document, binary, primitive["indices"])
                        .reshape(-1)
                        .astype(np.int64)
                    )
                else:
                    indices = np.arange(len(positions), dtype=np.int64)
                if len(indices) < 3:
                    continue
                homogeneous = np.c_[positions, np.ones(len(positions))]
                world = (matrix @ homogeneous.T).T[:, :3]
                triangles_world = world[indices.reshape(-1, 3)]
                usable = np.all(np.isfinite(triangles_world), axis=(1, 2))
                triangles_world = triangles_world[usable]
                if len(triangles_world) == 0:
                    continue

                colour = np.array([0.72, 0.7, 0.68], dtype=np.float64)
                if "material" in primitive and primitive["material"] < len(materials):
                    colour = _material_colour(materials[primitive["material"]])

                if "COLOR_0" in attributes:
                    vertex_colours = accessor(
                        document, binary, attributes["COLOR_0"]
                    ).astype(np.float64)
                    if vertex_colours.shape[1] == 4:
                        vertex_colours = vertex_colours[:, :3]
                    triangle_colours = vertex_colours[indices.reshape(-1, 3)].mean(axis=1)
                    triangle_colours = triangle_colours[usable]
                else:
                    triangle_colours = np.tile(colour, (len(triangles_world), 1))

                triangle_batches.append(triangles_world)
                colour_batches.append(triangle_colours)

        for child in node.get("children", []):
            walk(child, matrix)

    if nodes:
        scene_index = document.get("scene", 0)
        roots = document.get("scenes", [{}])[scene_index].get(
            "nodes", list(range(len(nodes)))
        )
    else:
        roots = []
    for root in roots:
        walk(root, np.eye(4))

    if not triangle_batches:
        return np.zeros((0, 3, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(triangle_batches, axis=0), np.concatenate(
        colour_batches, axis=0
    )
