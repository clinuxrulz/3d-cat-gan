"""A tiny GAN over the principal components of the cat fields.

With only thirty training cats, a generator that has to invent 64³ voxels from
scratch spends most of its time learning the mean shape. This script instead
does the obvious toy thing: project the training fields onto their leading
principal components, freeze that linear decoder into the generator's output
layer, and train a small MLP GAN over the coefficients. Every sample is then a
linear combination of real cats, so even a half-trained generator produces
recognisable animals.

The exported checkpoint still has the same int8 manifest/binary format the
browser reads: the final layers are simply the PCA decoder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_checkpoint import write_checkpoint


def principal_components(
    data: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(mean, basis, coefficients)` with coefficients in `[-1, 1]`."""

    count = len(data)
    flat = data.reshape(count, -1).astype(np.float64)
    mean = flat.mean(axis=0)
    centred = flat - mean
    gram = centred @ centred.T
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    rank = min(rank, int((values > 1e-8).sum()), count - 1)
    values = values[:rank]
    vectors = vectors[:, :rank]
    components = (centred.T @ vectors) / np.sqrt(np.maximum(values, 1e-12))
    coefficients = centred @ components
    largest = np.max(np.abs(coefficients), axis=0)
    largest[largest < 1e-8] = 1.0
    basis = (components * largest).T
    coefficients = coefficients / largest
    return mean, basis, coefficients


class PcaGenerator(nn.Module):
    """MLP over PCA coefficients; the last layers are fixed data bases."""

    def __init__(
        self,
        latent: int,
        hidden: int,
        rank_sdf: int,
        rank_colour: int,
        resolution: int,
        colour_resolution: int,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.latent = latent
        self.resolution = resolution
        self.colour_resolution = colour_resolution
        self.rank_sdf = rank_sdf
        self.rank_colour = rank_colour
        self.trunk_activation = activation
        self.sdf_activation = "tanh"
        self.colour_activation = "tanh"
        self.sdf_output = "none"
        self.colour_output = "sigmoid"

        hidden_activation = {
            "silu": nn.SiLU,
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
        }[activation]
        self.trunk = nn.Sequential(
            nn.Linear(latent, hidden),
            hidden_activation(),
            nn.Linear(hidden, hidden),
            hidden_activation(),
        )
        self.sdf_basis = nn.Sequential(nn.Linear(hidden, rank_sdf), nn.Tanh())
        self.colour_basis = nn.Sequential(nn.Linear(hidden, rank_colour), nn.Tanh())
        self.sdf_out = nn.Linear(rank_sdf, resolution**3)
        self.colour_out = nn.Linear(rank_colour, 3 * colour_resolution**3)
        for parameter in self.sdf_out.parameters():
            parameter.requires_grad_(False)
        for parameter in self.colour_out.parameters():
            parameter.requires_grad_(False)

    def install_bases(
        self,
        sdf_mean: np.ndarray,
        sdf_basis: np.ndarray,
        colour_mean: np.ndarray,
        colour_basis: np.ndarray,
    ) -> None:
        with torch.no_grad():
            self.sdf_out.weight.copy_(
                torch.from_numpy(sdf_basis.T.astype(np.float32))
            )
            self.sdf_out.bias.copy_(torch.from_numpy(sdf_mean.astype(np.float32)))
            self.colour_out.weight.copy_(
                torch.from_numpy(colour_basis.T.astype(np.float32))
            )
            self.colour_out.bias.copy_(
                torch.from_numpy(colour_mean.astype(np.float32))
            )

    def coefficients(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(z)
        return self.sdf_basis(hidden), self.colour_basis(hidden)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sdf_coefficients, colour_coefficients = self.coefficients(z)
        sdf = self.sdf_out(sdf_coefficients).view(
            -1, 1, self.resolution, self.resolution, self.resolution
        )
        colour = torch.sigmoid(
            self.colour_out(colour_coefficients)
        ).view(
            -1,
            3,
            self.colour_resolution,
            self.colour_resolution,
            self.colour_resolution,
        )
        return sdf, colour


class CoefficientCritic(nn.Module):
    def __init__(self, width: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


def gaussian_mapping(
    coefficients: np.ndarray, latent: int, seed: int
) -> np.ndarray:
    """A `(dim, latent)` map whose Gaussian output matches the data covariance."""

    rng = np.random.default_rng(seed)
    dim = coefficients.shape[1]
    covariance = np.cov(coefficients, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, 1e-8)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(latent, dim)))
    rotation = orthogonal.T
    return (vectors * np.sqrt(values)) @ rotation


def load_coefficients(
    data_path: Path,
    rank_sdf: int,
    rank_colour: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    archive = np.load(data_path)
    sdf = archive["sdf"].astype(np.float32)
    colour = archive["colour"].astype(np.float32) / 255.0

    sdf_mean, sdf_basis, sdf_coefficients = principal_components(sdf, rank_sdf)

    # The browser stores colour channel-major as [channel][z][y][x].
    colour_channels = colour.transpose(0, 4, 1, 2, 3)
    colour_clamped = np.clip(colour_channels, 0.015, 0.985)
    colour_logits = np.log(colour_clamped) - np.log1p(-colour_clamped)
    colour_mean, colour_basis, colour_coefficients = principal_components(
        colour_logits, rank_colour
    )
    return (
        sdf_mean,
        sdf_basis,
        sdf_coefficients.astype(np.float32),
        colour_mean,
        colour_basis,
        colour_coefficients.astype(np.float32),
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "cats64.npz")
    parser.add_argument("--out", type=Path, default=root / "public" / "models")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root / "training" / "checkpoints" / "catgan.pt",
    )
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--rank-sdf", type=int, default=24)
    parser.add_argument("--rank-colour", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--g-lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--activation",
        choices=["silu", "relu", "tanh"],
        default="silu",
    )
    parser.add_argument("--save-every", type=int, default=500)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    (
        sdf_mean,
        sdf_basis,
        sdf_coefficients,
        colour_mean,
        colour_basis,
        colour_coefficients,
    ) = load_coefficients(args.data, args.rank_sdf, args.rank_colour)

    # The decoder is frozen, so its row count is the PCA rank actually used.
    rank_sdf = sdf_basis.shape[0]
    rank_colour = colour_basis.shape[0]
    real = torch.from_numpy(
        np.concatenate([sdf_coefficients, colour_coefficients], axis=1)
    ).to(device)
    width = real.shape[1]
    print(
        f"{len(real)} cats, decoders {sdf_basis.shape} and {colour_basis.shape}"
    )

    generator = PcaGenerator(
        latent=args.latent,
        hidden=args.hidden,
        rank_sdf=rank_sdf,
        rank_colour=rank_colour,
        resolution=64,
        colour_resolution=32,
        activation=args.activation,
    ).to(device)
    generator.install_bases(sdf_mean, sdf_basis, colour_mean, colour_basis)
    critic = CoefficientCritic(width).to(device)

    mapping = gaussian_mapping(real.detach().cpu().numpy(), args.latent, args.seed)
    mapping_t = torch.from_numpy(mapping.astype(np.float32)).to(device)
    real_mean = real.mean(dim=0)
    real_var = real.var(dim=0, unbiased=False)

    opt_g = torch.optim.Adam(
        [p for p in generator.parameters() if p.requires_grad],
        lr=args.g_lr,
        betas=(0.5, 0.999),
    )
    opt_d = torch.optim.Adam(critic.parameters(), lr=args.d_lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    started = time.time()

    # Supervised warm-up: learn the covariance-matching Gaussian map. This is a
    # linear target, so a couple of hundred steps get close and avoid a
    # collapsed mode at the start of adversarial training.
    for step in range(1, args.warmup + 1):
        z = torch.randn(args.batch, args.latent, device=device)
        target = torch.tanh(z @ mapping_t.T)
        sdf_coefficients, colour_coefficients = generator.coefficients(z)
        output = torch.cat([sdf_coefficients, colour_coefficients], dim=1)
        loss = F.mse_loss(output, target)
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
        if step % 100 == 0 or step == args.warmup:
            print(f"warmup {step}/{args.warmup} mse {loss.item():.5f}", flush=True)

    for step in range(1, args.steps + 1):
        z = torch.randn(args.batch, args.latent, device=device)
        sdf_coefficients, colour_coefficients = generator.coefficients(z)
        fake = torch.cat([sdf_coefficients, colour_coefficients], dim=1)

        real_batch = real[torch.randint(0, len(real), (args.batch,), device=device)]
        real_logits = critic(real_batch)
        fake_logits = critic(fake.detach())
        d_loss = bce(real_logits, torch.full_like(real_logits, 0.9)) + bce(
            fake_logits, torch.zeros_like(fake_logits)
        )
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        z = torch.randn(args.batch, args.latent, device=device)
        sdf_coefficients, colour_coefficients = generator.coefficients(z)
        fake = torch.cat([sdf_coefficients, colour_coefficients], dim=1)
        fake_logits = critic(fake)
        g_loss = bce(fake_logits, torch.ones_like(fake_logits))
        # Keep the batch spread close to the data spread; a plain GAN on 30
        # samples is otherwise very happy to collapse onto the mean cat.
        moment_loss = F.mse_loss(fake.mean(dim=0), real_mean) + F.mse_loss(
            fake.var(dim=0, unbiased=False), real_var
        )
        g_loss = g_loss + 4.0 * moment_loss
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        if step % 100 == 0 or step == args.steps:
            elapsed = time.time() - started
            print(
                f"step {step}/{args.steps} d {d_loss.item():.3f} "
                f"g {g_loss.item():.3f} spread {moment_loss.item():.4f} "
                f"{elapsed:.0f}s",
                flush=True,
            )
        if args.save_every > 0 and step % args.save_every == 0:
            torch.save(
                {
                    "kind": "pca",
                    "state_dict": generator.state_dict(),
                    "config": {
                        "latent": args.latent,
                        "hidden": args.hidden,
                        "rank_sdf": rank_sdf,
                        "rank_colour": rank_colour,
                        "resolution": 64,
                        "colour_resolution": 32,
                        "activation": args.activation,
                    },
                    "coefficients": {
                        "mean": real_mean.detach().cpu().numpy(),
                        "var": real_var.detach().cpu().numpy(),
                    },
                },
                args.checkpoint,
            )

    # Always save the final generator, even when --save-every is 0 or the step
    # count is not a multiple of it. Sampling a run should never need a lucky
    # checkpoint interval.
    torch.save(
        {
            "kind": "pca",
            "state_dict": generator.state_dict(),
            "config": {
                "latent": args.latent,
                "hidden": args.hidden,
                "rank_sdf": rank_sdf,
                "rank_colour": rank_colour,
                "resolution": 64,
                "colour_resolution": 32,
                "activation": args.activation,
            },
            "coefficients": {
                "mean": real_mean.detach().cpu().numpy(),
                "var": real_var.detach().cpu().numpy(),
            },
        },
        args.checkpoint,
    )

    info = {
        "steps": args.steps,
        "warmup": args.warmup,
        "batch": args.batch,
        "models": len(real),
        "ranks": [int(rank_sdf), int(rank_colour)],
        "seed": args.seed,
        "seconds": round(time.time() - started, 1),
        "device": str(device),
        "method": "pca-coefficient-gan",
    }
    write_checkpoint(generator, args.out / "catgan.json", args.out / "catgan.bin", info)
    print(f"wrote {args.out / 'catgan.json'} and {args.out / 'catgan.bin'}")


if __name__ == "__main__":
    main()
