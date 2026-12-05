#!/usr/bin/env python3
"""Export a latent-as-mixture-of-real-cats model for the browser.

For small datasets the PCA-coefficient GAN can wander off the data manifold, so
some latents decode to non-cat blobs.  This model never leaves the manifold:
the latent is a softmax over real cat coefficients, so the output is always a
convex combination of real cats.

The whole thing is a two-step linear map, encoded in the existing
`catgan-int8-v1` format:

    trunk.0       z (K) -> softmax(T * z)          softmax activation
    sdf.basis     weights -> SDF PCA coefficients  linear
    sdf.out       coefficients -> 64^3 SDF         frozen basis
    colour.basis  weights -> colour coefficients   linear
    colour.out    coefficients -> 32^3 RGB         frozen basis

so no new generator type is needed; only the softmax activation is new.

Usage:
    python training/export_mixture.py \
        --data data/cats64_merged.npz \
        --out-json public/models_mixture/catgan.json \
        --out-bin public/models_mixture/catgan.bin
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from latent_influence import mixture_influence, top_indices
from train_pca_gan import load_coefficients

FORMAT = "catgan-int8-v1"


def pack(
    weight: np.ndarray,
    bias: np.ndarray,
    activation: str,
    identifier: str,
) -> tuple[dict, bytes]:
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    bias = np.ascontiguousarray(bias, dtype=np.float32)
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
        "id": identifier,
        "in": int(in_features),
        "out": int(out_features),
        "activation": activation,
        "quantization": "int8",
    }
    return spec, bytes(blob)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "cats64_merged.npz")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=root / "public" / "models_mixture" / "catgan.json",
    )
    parser.add_argument(
        "--out-bin",
        type=Path,
        default=root / "public" / "models_mixture" / "catgan.bin",
    )
    parser.add_argument("--rank-sdf", type=int, default=48)
    parser.add_argument("--rank-colour", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=8.0)
    parser.add_argument(
        "--influential-count",
        type=int,
        default=8,
        help="how many high-impact latent sliders to mark for the UI",
    )
    parser.add_argument(
        "--max-prototypes",
        type=int,
        default=0,
        help="keep only the first N cats (0 = all)",
    )
    args = parser.parse_args()

    (
        sdf_mean,
        sdf_basis,
        sdf_coeff,
        colour_mean,
        colour_basis,
        colour_coeff,
    ) = load_coefficients(args.data, args.rank_sdf, args.rank_colour)

    if args.max_prototypes > 0:
        sdf_coeff = sdf_coeff[: args.max_prototypes]
        colour_coeff = colour_coeff[: args.max_prototypes]
    num_cats = len(sdf_coeff)

    temperature = float(args.temperature)
    identity = np.eye(num_cats, dtype=np.float32) * temperature

    layers = []
    binary = bytearray()
    for spec, blob in (
        pack(identity, np.zeros(num_cats), "softmax", "trunk.0"),
        pack(
            sdf_coeff.T.astype(np.float32),
            np.zeros(args.rank_sdf),
            "none",
            "sdf.basis",
        ),
        pack(
            sdf_basis.T.astype(np.float32),
            sdf_mean.astype(np.float32),
            "none",
            "sdf.out",
        ),
        pack(
            colour_coeff.T.astype(np.float32),
            np.zeros(args.rank_colour),
            "none",
            "colour.basis",
        ),
        pack(
            colour_basis.T.astype(np.float32),
            colour_mean.astype(np.float32),
            "none",
            "colour.out",
        ),
    ):
        layers.append(spec)
        binary += blob

    influence = mixture_influence(sdf_coeff, sdf_basis, temperature)
    influential = top_indices(influence, min(args.influential_count, num_cats))

    manifest = {
        "format": FORMAT,
        "latent": int(num_cats),
        "resolution": 64,
        "colourResolution": 32,
        "layers": layers,
        "sdfOutput": "none",
        "colourOutput": "sigmoid",
        "sdfScale": 1.0,
        "influential": influential,
        "training": {
            "method": "prototype-mixture",
            "temperature": temperature,
            "prototypes": int(num_cats),
            "rankSdf": int(args.rank_sdf),
            "rankColour": int(args.rank_colour),
            "data": str(args.data),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_bin.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(manifest, indent=2) + "\n")
    args.out_bin.write_bytes(bytes(binary))
    print(f"manifest {args.out_json} ({args.out_json.stat().st_size / 1024:.1f} KiB)")
    print(
        f"binary   {args.out_bin} "
        f"({args.out_bin.stat().st_size / 1024 / 1024:.2f} MiB)"
    )
    print(f"prototypes {num_cats}, temperature {temperature:g}")


if __name__ == "__main__":
    main()
