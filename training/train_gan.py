"""Train the little cat GAN.

The generator is deliberately small enough to run in a phone browser: a
128-dimensional latent goes through a two-layer SiLU trunk, then two low-rank
heads. A rank-32 basis expands into the 64³ SDF, and a rank-16 basis expands
into the 32³ RGB field. Training uses a 3D convolutional critic on the
downsampled signed-distance field plus colour.

Usage:
    python training/train_gan.py --data data/cats64.npz --steps 3000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_checkpoint import write_checkpoint


class Generator(nn.Module):
    def __init__(
        self,
        latent: int = 128,
        hidden: int = 192,
        rank_sdf: int = 32,
        rank_colour: int = 16,
        resolution: int = 64,
        colour_resolution: int = 32,
        sdf_output: str = "tanh",
    ) -> None:
        super().__init__()
        self.latent = latent
        self.resolution = resolution
        self.colour_resolution = colour_resolution
        self.sdf_output = sdf_output
        self.trunk = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.sdf_basis = nn.Sequential(nn.Linear(hidden, rank_sdf), nn.SiLU())
        self.sdf_out = nn.Linear(rank_sdf, resolution**3)
        self.colour_basis = nn.Sequential(nn.Linear(hidden, rank_colour), nn.SiLU())
        self.colour_out = nn.Linear(rank_colour, 3 * colour_resolution**3)

    def initialise_mean(self, mean_sdf: torch.Tensor, mean_colour: torch.Tensor) -> None:
        with torch.no_grad():
            nn.init.normal_(self.sdf_out.weight, std=0.002)
            nn.init.normal_(self.colour_out.weight, std=0.002)
            sdf_target = mean_sdf.reshape(-1)
            if self.sdf_output == "tanh":
                # tanh is bounded, so the bias must be the inverse-tanh of the
                # mean field. This is the original behaviour.
                self.sdf_out.bias.copy_(torch.atanh(torch.clamp(sdf_target, -0.97, 0.97)))
            else:
                # A linear head can represent the mean directly. The cat SDF
                # is mostly positive and a tanh head saturates at +1, which
                # makes the generator learn only the mean blob.
                self.sdf_out.bias.copy_(sdf_target)
            colour_target = torch.clamp(mean_colour.reshape(-1), 0.02, 0.98)
            self.colour_out.bias.copy_(torch.logit(colour_target))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(z)
        sdf = self.sdf_out(self.sdf_basis(hidden))
        if self.sdf_output == "tanh":
            sdf = torch.tanh(sdf)
        sdf = sdf.view(-1, 1, self.resolution, self.resolution, self.resolution)
        colour = torch.sigmoid(self.colour_out(self.colour_basis(hidden)))
        colour = colour.view(
            -1, 3, self.colour_resolution, self.colour_resolution, self.colour_resolution
        )
        return sdf, colour


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(4, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, sdf: torch.Tensor, colour: torch.Tensor) -> torch.Tensor:
        if sdf.shape[-1] != colour.shape[-1]:
            sdf = F.avg_pool3d(sdf, sdf.shape[-1] // colour.shape[-1])
        features = self.net(torch.cat([sdf, colour], dim=1))
        pooled = F.adaptive_avg_pool3d(features, 1).flatten(1)
        return self.head(pooled)


def augment(sdf: torch.Tensor, colour: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.rand(()) < 0.5:
        sdf = torch.flip(sdf, dims=(-1,))
        colour = torch.flip(colour, dims=(-1,))
    if torch.rand(()) < 0.5:
        sdf = torch.flip(sdf, dims=(-3,))
        colour = torch.flip(colour, dims=(-3,))
    quarter_turns = int(torch.randint(0, 4, (1,)).item())
    if quarter_turns:
        sdf = torch.rot90(sdf, quarter_turns, dims=(-3, -1))
        colour = torch.rot90(colour, quarter_turns, dims=(-3, -1))
    return sdf, colour


def load_dataset(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    archive = np.load(path)
    sdf = torch.from_numpy(archive["sdf"].astype(np.float32)).unsqueeze(1)
    colour = torch.from_numpy(archive["colour"].astype(np.float32) / 255.0)
    colour = colour.permute(0, 4, 1, 2, 3).contiguous()
    return sdf.to(device), colour.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data", type=Path, default=root / "data" / "cats64.npz")
    parser.add_argument("--out", type=Path, default=root / "public" / "models")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root / "training" / "checkpoints" / "catgan.pt",
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--rank-sdf", type=int, default=32)
    parser.add_argument("--rank-colour", type=int, default=16)
    parser.add_argument(
        "--sdf-output",
        choices=["tanh", "none"],
        default="tanh",
        help="none is better for the full-field SDF; tanh is the legacy head",
    )
    parser.add_argument("--g-lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=4e-4)
    parser.add_argument(
        "--moment-weight",
        type=float,
        default=0.0,
        help="match per-voxel mean/variance; helps a plain GAN avoid the mean blob",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    sdf_data, colour_data = load_dataset(args.data, device)
    count = len(sdf_data)
    print(f"loaded {count} volumes from {args.data}")

    resolution = sdf_data.shape[-1]
    colour_resolution = colour_data.shape[-1]
    mean_sdf = sdf_data.mean(dim=0)
    mean_colour = colour_data.mean(dim=0)
    var_sdf = sdf_data.var(dim=0, unbiased=False)

    generator = Generator(
        latent=args.latent,
        hidden=args.hidden,
        rank_sdf=args.rank_sdf,
        rank_colour=args.rank_colour,
        resolution=resolution,
        colour_resolution=colour_resolution,
        sdf_output=args.sdf_output,
    ).to(device)
    generator.initialise_mean(mean_sdf, mean_colour)
    critic = Critic().to(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=args.g_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(critic.parameters(), lr=args.d_lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    started = time.time()

    # A short supervised warm-up pins the output layer near the mean cat and
    # makes the first adversarial steps far less noisy.
    for step in range(args.warmup):
        indices = torch.randint(0, count, (args.batch,), device=device)
        target_sdf = sdf_data[indices]
        target_colour = colour_data[indices]
        z = torch.randn(args.batch, args.latent, device=device)
        fake_sdf, fake_colour = generator(z)
        loss = F.mse_loss(fake_sdf, target_sdf) + F.mse_loss(fake_colour, target_colour)
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
        if step % 50 == 0 or step == args.warmup - 1:
            print(f"warmup {step + 1}/{args.warmup} mse {loss.item():.5f}")

    for step in range(1, args.steps + 1):
        indices = torch.randint(0, count, (args.batch,), device=device)
        real_sdf, real_colour = augment(sdf_data[indices], colour_data[indices])

        z = torch.randn(args.batch, args.latent, device=device)
        fake_sdf, fake_colour = generator(z)

        real_logits = critic(real_sdf, real_colour)
        fake_logits = critic(fake_sdf.detach(), fake_colour.detach())
        d_loss = bce(real_logits, torch.full_like(real_logits, 0.9)) + bce(
            fake_logits, torch.zeros_like(fake_logits)
        )
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        z = torch.randn(args.batch, args.latent, device=device)
        fake_sdf, fake_colour = generator(z)
        fake_logits = critic(fake_sdf, fake_colour)
        g_loss = bce(fake_logits, torch.ones_like(fake_logits))
        moment_loss = F.mse_loss(fake_sdf.mean(dim=0), mean_sdf) + F.mse_loss(
            fake_sdf.var(dim=0, unbiased=False), var_sdf
        )
        if args.moment_weight:
            g_loss = g_loss + args.moment_weight * moment_loss
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        if step % 25 == 0 or step == args.steps:
            elapsed = time.time() - started
            print(
                f"step {step}/{args.steps} "
                f"d {d_loss.item():.3f} g {g_loss.item():.3f} "
                f"spread {moment_loss.item():.4f} {elapsed:.0f}s",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0:
            torch.save(
                {
                    "state_dict": generator.state_dict(),
                    "config": {
                        "latent": args.latent,
                        "hidden": args.hidden,
                        "rank_sdf": args.rank_sdf,
                        "rank_colour": args.rank_colour,
                        "resolution": resolution,
                        "colour_resolution": colour_resolution,
                        "sdf_output": args.sdf_output,
                    },
                },
                args.checkpoint,
            )

    torch.save(
        {
            "state_dict": generator.state_dict(),
            "config": {
                "latent": args.latent,
                "hidden": args.hidden,
                "rank_sdf": args.rank_sdf,
                "rank_colour": args.rank_colour,
                "resolution": resolution,
                "colour_resolution": colour_resolution,
                "sdf_output": args.sdf_output,
            },
        },
        args.checkpoint,
    )

    info = {
        "steps": args.steps,
        "warmup": args.warmup,
        "batch": args.batch,
        "models": count,
        "seed": args.seed,
        "seconds": round(time.time() - started, 1),
        "device": str(device),
    }
    write_checkpoint(generator, args.out / "catgan.json", args.out / "catgan.bin", info)
    print(f"wrote {args.out / 'catgan.json'} and {args.out / 'catgan.bin'}")


if __name__ == "__main__":
    main()
