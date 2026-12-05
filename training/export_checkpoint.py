"""Export a trained generator as the browser's int8 checkpoint.

The binary layout is intentionally boring so the TypeScript loader stays
small. Each int8 layer is written output-major as:

    float32 scales[out]
    float32 biases[out]
    int8    weights[out * in]
    zero padding to a 4-byte boundary

Float32 layers use `biases[out]` then `weights[out * in]`.

Usage:
    python training/export_checkpoint.py --checkpoint training/checkpoints/catgan.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

FORMAT = "catgan-int8-v1"


def _linear_layers(model: torch.nn.Module) -> list[tuple[str, torch.nn.Linear, str]]:
    trunk_activation = getattr(model, "trunk_activation", "silu")
    return [
        ("trunk.0", model.trunk[0], trunk_activation),
        ("trunk.1", model.trunk[2], trunk_activation),
        ("sdf.basis", model.sdf_basis[0], getattr(model, "sdf_activation", "silu")),
        ("sdf.out", model.sdf_out, "none"),
        (
            "colour.basis",
            model.colour_basis[0],
            getattr(model, "colour_activation", "silu"),
        ),
        ("colour.out", model.colour_out, "none"),
    ]


def _pack_layer(
    linear: torch.nn.Linear, activation: str, quantization: str
) -> tuple[dict, bytes]:
    weight = linear.weight.detach().cpu().float().numpy()
    bias = (
        linear.bias.detach().cpu().float().numpy()
        if linear.bias is not None
        else np.zeros(weight.shape[0], dtype=np.float32)
    )
    out_features, in_features = weight.shape
    blob = bytearray()

    if quantization == "int8":
        largest = np.max(np.abs(weight), axis=1)
        scales = np.where(largest > 0, largest / 127.0, 1.0).astype(np.float32)
        quantized = np.clip(
            np.rint(weight / scales[:, None]), -127, 127
        ).astype(np.int8)
        blob += scales.astype("<f4").tobytes()
        blob += bias.astype("<f4").tobytes()
        blob += quantized.astype(np.int8).tobytes()
    elif quantization == "f32":
        blob += bias.astype("<f4").tobytes()
        blob += weight.astype("<f4").tobytes()
    else:
        raise ValueError(f"unknown quantization {quantization}")

    while len(blob) % 4:
        blob.append(0)

    spec = {
        "id": "",
        "in": int(in_features),
        "out": int(out_features),
        "activation": activation,
        "quantization": quantization,
    }
    return spec, bytes(blob)


def _influential_indices(model: torch.nn.Module, top: int = 8) -> list[int]:
    """Best-effort UI hint; full-field generators may not support it."""

    try:
        from latent_influence import mlp_influence, top_indices

        basis = model.sdf_out.weight.detach().cpu().numpy().T
        values = mlp_influence(model, basis, count=32)
        return top_indices(values, min(top, model.latent))
    except Exception:  # noqa: BLE001 - the hint is optional
        return []


def write_checkpoint(
    model: torch.nn.Module,
    json_path: Path,
    binary_path: Path,
    training: dict | None = None,
) -> None:
    layers = []
    binary = bytearray()
    for identifier, linear, activation in _linear_layers(model):
        spec, blob = _pack_layer(linear, activation, "int8")
        spec["id"] = identifier
        layers.append(spec)
        binary += blob

    spec = {
        "format": FORMAT,
        "latent": int(model.latent),
        "resolution": int(model.resolution),
        "colourResolution": int(model.colour_resolution),
        "layers": layers,
        "sdfOutput": getattr(model, "sdf_output", "tanh"),
        "colourOutput": getattr(model, "colour_output", "sigmoid"),
        "sdfScale": 1.0,
        "training": training or {},
    }
    influential = _influential_indices(model)
    if influential:
        spec["influential"] = influential

    json_path.parent.mkdir(parents=True, exist_ok=True)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(spec, indent=2) + "\n")
    binary_path.write_bytes(bytes(binary))
    print(f"manifest {json_path} ({json_path.stat().st_size / 1024:.1f} KiB)")
    print(f"binary   {binary_path} ({binary_path.stat().st_size / 1024 / 1024:.2f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--checkpoint", type=Path, default=root / "training" / "checkpoints" / "catgan.pt")
    parser.add_argument("--out-json", type=Path, default=root / "public" / "models" / "catgan.json")
    parser.add_argument("--out-bin", type=Path, default=root / "public" / "models" / "catgan.bin")
    args = parser.parse_args()

    from train_gan import Generator
    from train_pca_gan import PcaGenerator

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = payload["config"]
    kind = payload.get("kind", "dense")
    model_class = PcaGenerator if kind == "pca" else Generator
    generator = model_class(**config)
    generator.load_state_dict(payload["state_dict"])
    generator.eval()
    write_checkpoint(generator, args.out_json, args.out_bin, {"source": str(args.checkpoint)})


if __name__ == "__main__":
    main()
