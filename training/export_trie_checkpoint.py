#!/usr/bin/env python3
"""Export a trained soft-trie generator for the browser.

The shipped checkpoint is a plain int8 MLP.  A trie checkpoint needs a little
more structure, so this writes a `catgan-int8-v2` manifest with a `trie`
section plus the same int8 basis layers the app already understands.

Binary layout, in order:

    [trie parameters, all float32, in the order below]
    [4-byte alignment]
    [int8 layers: sdf.out, colour.out]

Trie parameters, in order, depending on the mode:

    gate_w          (gateRows, latent)      hyperplane gates
    gate_b          (gateRows)
    path_w          (depth, latent)         path gates with a learned projection
    leaf_theta      (numLeaves, outDim)     static leaves
    shared_w        (outDim, latent)        shared leaves
    leaf_b          (numLeaves, outDim)     linear/shared leaves
    leaf_w          (numLeaves, outDim, latent)  linear leaves
    leaf_out_bias   (numLeaves, outDim)     ReLU leaves

`pathScale` lives in the manifest because it is only `depth` floats.

Usage:
    python training/export_trie_checkpoint.py \
        --checkpoint .scratch/dataeff/model_count30_trie-path-proj-d5_seed1.pt \
        --data data/cats64.npz \
        --out-json public/models_trie/catgan.json \
        --out-bin public/models_trie/catgan.bin
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from experiment_soft_trie import Config
from train_pca_gan import load_coefficients

FORMAT = "catgan-int8-v2"


def _f32(values) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def _pack_int8(weight: np.ndarray, bias: np.ndarray) -> tuple[dict, bytes]:
    weight = np.asarray(weight, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    out_features, in_features = weight.shape
    largest = np.max(np.abs(weight), axis=1)
    scales = np.where(largest > 0, largest / 127.0, 1.0).astype(np.float32)
    quantized = np.clip(
        np.rint(weight / scales[:, None]), -127, 127
    ).astype(np.int8)
    blob = bytearray()
    blob += scales.astype("<f4").tobytes()
    blob += bias.astype("<f4").tobytes()
    blob += quantized.astype(np.int8).tobytes()
    while len(blob) % 4:
        blob.append(0)
    spec = {
        "in": int(in_features),
        "out": int(out_features),
        "activation": "none",
        "quantization": "int8",
    }
    return spec, bytes(blob)


def _infer_latent(config: dict, state: dict) -> int:
    for key, axis in (
        ("gate_w", 1),
        ("path_w", 1),
        ("shared_w", 1),
        ("leaf_w", 2),
    ):
        if key in state:
            return int(state[key].shape[axis])
    raise SystemExit(
        "cannot infer latent size for this trie; pass --latent"
    )


def export(
    checkpoint_path: Path,
    data_path: Path,
    out_json: Path,
    out_bin: Path,
    rank_sdf: int,
    rank_colour: int,
    latent: int | None,
) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    state = {
        key: value.detach().cpu().float().numpy()
        for key, value in payload["state_dict"].items()
    }
    if latent is None:
        latent = int(payload.get("latent", 0)) or _infer_latent(config, state)
    cfg = Config(**config)

    if cfg.kind != "trie":
        raise SystemExit(f"{checkpoint_path} is a {cfg.kind}, not a trie")

    out_dim = rank_sdf + rank_colour
    depth = int(cfg.depth)
    num_internal = (1 << depth) - 1
    num_leaves = 1 << depth
    gate_rows = num_internal + 1

    (
        sdf_mean,
        sdf_basis,
        _sdf_coeff,
        colour_mean,
        colour_basis,
        _colour_coeff,
    ) = load_coefficients(data_path, rank_sdf, rank_colour)

    binary = bytearray()

    if cfg.gate_mode == "hyperplane":
        binary += _f32(state["gate_w"])
    binary += _f32(state["gate_b"])
    if cfg.gate_mode == "path" and cfg.path_proj:
        binary += _f32(state["path_w"])

    if cfg.leaf_mode == "static":
        binary += _f32(state["leaf_theta"])
    elif cfg.leaf_mode == "shared":
        binary += _f32(state["shared_w"])
        binary += _f32(state["leaf_b"])
    else:  # linear
        binary += _f32(state["leaf_b"])
        binary += _f32(state["leaf_w"])

    if cfg.residual:
        binary += _f32(state["residual_w"])
        binary += _f32(state["residual_b"])

    if cfg.expert_activation == "relu":
        binary += _f32(state["leaf_out_bias"])

    while len(binary) % 4:
        binary.append(0)

    resolution = 64
    colour_resolution = 32
    sdf_spec, sdf_blob = _pack_int8(
        sdf_basis.T.astype(np.float32), sdf_mean.astype(np.float32)
    )
    sdf_spec["id"] = "sdf.out"
    colour_spec, colour_blob = _pack_int8(
        colour_basis.T.astype(np.float32), colour_mean.astype(np.float32)
    )
    colour_spec["id"] = "colour.out"
    binary += sdf_blob
    binary += colour_blob

    path_scale = (
        state["path_scale"].tolist()
        if cfg.gate_mode == "path"
        else None
    )

    manifest = {
        "format": FORMAT,
        "generator": "trie",
        "latent": int(latent),
        "resolution": resolution,
        "colourResolution": colour_resolution,
        "sdfOutput": "none",
        "colourOutput": "sigmoid",
        "sdfScale": 1.0,
        "trie": {
            "depth": depth,
            "beta": float(cfg.beta),
            "gateMode": cfg.gate_mode,
            "pathProj": bool(cfg.path_proj),
            "leafMode": cfg.leaf_mode,
            "expertActivation": cfg.expert_activation,
            "bound": cfg.bound,
            "outDim": int(out_dim),
            "rankSdf": int(rank_sdf),
            "rankColour": int(rank_colour),
            "gateRows": int(gate_rows),
            "numInternal": int(num_internal),
            "numLeaves": int(num_leaves),
            "pathScale": path_scale,
            "residual": bool(cfg.residual),
            "hasLeafOutBias": cfg.expert_activation == "relu",
        },
        "layers": [sdf_spec, colour_spec],
        "training": {
            "source": str(checkpoint_path),
            "trainCount": int(payload.get("train_count", 0)),
            "seed": int(payload.get("seed", 0)),
            "method": "soft-trie",
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2) + "\n")
    out_bin.write_bytes(bytes(binary))
    print(f"manifest {out_json} ({out_json.stat().st_size / 1024:.1f} KiB)")
    print(f"binary   {out_bin} ({out_bin.stat().st_size / 1024 / 1024:.2f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-bin", type=Path, required=True)
    parser.add_argument("--rank-sdf", type=int, default=24)
    parser.add_argument("--rank-colour", type=int, default=10)
    parser.add_argument(
        "--latent",
        type=int,
        default=None,
        help="override latent size when the checkpoint does not store it",
    )
    args = parser.parse_args()
    export(
        args.checkpoint,
        args.data,
        args.out_json,
        args.out_bin,
        args.rank_sdf,
        args.rank_colour,
        args.latent,
    )


if __name__ == "__main__":
    main()
