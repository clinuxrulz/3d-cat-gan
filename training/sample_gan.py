#!/usr/bin/env python3
"""Sample a trained full-field checkpoint and write a contact sheet.

The sheet shows three orthogonal occupancy projections per sample: top (XY),
front (XZ) and side (YZ). That is enough to spot blobs, collapsed samples and
models that learned the wrong orientation without needing a browser.

    python training/sample_gan.py \\
        --checkpoint training/checkpoints/catgan_full.pt \\
        --out .scratch/samples.png --count 32
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from train_gan import Generator
from train_pca_gan import PcaGenerator


def write_png(path: Path, rgb: np.ndarray) -> None:
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def load_generator(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model_class = PcaGenerator if checkpoint.get("kind") == "pca" else Generator
    generator = model_class(**config).to(device)
    generator.load_state_dict(checkpoint["state_dict"])
    generator.eval()
    return generator, config


def projections(sdf: torch.Tensor) -> list[np.ndarray]:
    inside = (sdf.detach().cpu().numpy() < 0).astype(np.uint8)
    return [
        inside.max(axis=0),
        inside.max(axis=1),
        inside.max(axis=2),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(".scratch/samples.png"))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--sdf-offset",
        type=float,
        default=0.0,
        help="add to the SDF before thresholding; a small value removes the body-diagonal spike",
    )
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    generator, config = load_generator(args.checkpoint, device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        z = torch.randn(args.count, config["latent"], device=device)
        sdf, _ = generator(z)
        sdf = sdf + args.sdf_offset

    cells = []
    gap = 2
    for index in range(args.count):
        views = projections(sdf[index, 0])
        cell = np.concatenate([np.pad(v, 1) for v in views], axis=1)
        cells.append(cell)

    scale = max(1, args.scale)
    cell_height, cell_width = cells[0].shape
    rows = (len(cells) + args.columns - 1) // args.columns
    sheet = np.full(
        (
            rows * (cell_height * scale + gap) + gap,
            args.columns * (cell_width * scale + gap) + gap,
        ),
        30,
        dtype=np.uint8,
    )
    for index, cell in enumerate(cells):
        row, column = divmod(index, args.columns)
        y = gap + row * (cell_height * scale + gap)
        x = gap + column * (cell_width * scale + gap)
        enlarged = np.kron(cell, np.ones((scale, scale), dtype=np.uint8)) * 225
        sheet[y : y + enlarged.shape[0], x : x + enlarged.shape[1]] = enlarged

    rgb = np.repeat(sheet[:, :, None], 3, axis=2)
    write_png(args.out, rgb)
    print(f"wrote {args.out} ({args.count} samples, {args.columns} columns)")


if __name__ == "__main__":
    main()
