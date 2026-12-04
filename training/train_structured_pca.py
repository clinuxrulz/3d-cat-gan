#!/usr/bin/env python3
"""Retrain the PCA-coefficient GAN with a structured latent.

The shipped checkpoint has two visible problems:

  * its coefficients collapse to about 1/3 of the data std, which decodes to
    cats roughly 5.7x too small and too similar to each other;
  * its 128 latent axes are a random rotation of the PCA coefficients, so a
    single slider moves in a direction unrelated to any shape feature and
    usually produces a non-cat mesh.

This keeps the frozen PCA decoder and the same MLP trunk, but changes how the
latent is used and how the spread is protected:

  * structured latent: latent dim j drives PCA coefficient j, scaled by that
    coefficient's std, so a slider moves along a real shape mode;
  * normalised moment loss: a variance mismatch costs O(1), comparable to the
    adversarial BCE, instead of the ~0.0025 absolute MSE that was ignored;
  * warm-up anchor: the critic may refine the manifold but cannot collapse the
    distribution back onto the mean.

The checkpoint uses the same layout as train_pca_gan.py, so
export_checkpoint.py ships it unchanged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_pca_gan import (
    CoefficientCritic,
    PcaGenerator,
    load_coefficients,
)


def pairwise_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return inter / union.clamp_min(1)


def evaluate(
    model: PcaGenerator,
    real_coeff: torch.Tensor,
    real_occ: torch.Tensor,
) -> dict:
    model.eval()
    torch.manual_seed(7)
    z = torch.randn(64, model.latent)
    with torch.no_grad():
        sdf_c, col_c = model.coefficients(z)
        coeff = torch.cat([sdf_c, col_c], dim=1)
        sdf = model.sdf_out(sdf_c)
    occ = (sdf < 0).float()
    iou_gg = pairwise_iou(occ, occ)
    off = iou_gg[~torch.eye(len(iou_gg), dtype=torch.bool)]
    best = pairwise_iou(occ, real_occ).max(dim=1).values
    result = {
        "inside": float(occ.mean()),
        "pairwise_iou": float(off.mean()),
        "best_real_iou": float(best.mean()),
        "coeff_std": float(coeff.std(0).mean()),
    }
    print(
        f"  inside {result['inside']:.4f} "
        f"pairIoU {result['pairwise_iou']:.3f} "
        f"best-real {result['best_real_iou']:.3f} "
        f"coeffStd {result['coeff_std']:.3f}",
        flush=True,
    )
    return result


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "cats64_merged.npz")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root / "training" / "checkpoints" / "catgan_structured_pca.pt",
    )
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--rank-sdf", type=int, default=32)
    parser.add_argument("--rank-colour", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--g-lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=4e-4)
    parser.add_argument("--anchor", type=float, default=300.0)
    parser.add_argument("--moment", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    (
        sdf_mean,
        sdf_basis,
        sdf_coeff,
        colour_mean,
        colour_basis,
        colour_coeff,
    ) = load_coefficients(args.data, args.rank_sdf, args.rank_colour)
    real_coeff_np = np.concatenate([sdf_coeff, colour_coeff], axis=1)
    real_coeff = torch.from_numpy(real_coeff_np.astype(np.float32)).to(device)
    out_dim = real_coeff.shape[1]
    latent = out_dim

    # Structured mapping: dim j -> PCA coefficient j, scaled by its std.
    std = torch.from_numpy(real_coeff_np.std(0).astype(np.float32)).to(device)
    mapping = torch.zeros(out_dim, latent, device=device)
    mapping[torch.arange(out_dim), torch.arange(out_dim)] = std

    model = PcaGenerator(
        latent,
        args.hidden,
        args.rank_sdf,
        args.rank_colour,
        64,
        32,
        "relu",
    )
    model.install_bases(sdf_mean, sdf_basis, colour_mean, colour_basis)
    model.to(device)
    critic = CoefficientCritic(out_dim).to(device)

    opt_g = torch.optim.Adam(model.parameters(), lr=args.g_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(critic.parameters(), lr=args.d_lr, betas=(0.5, 0.999))
    bce = torch.nn.BCEWithLogitsLoss()

    real_mean = real_coeff.mean(0)
    real_var = real_coeff.var(0, unbiased=False)
    real_std = real_var.sqrt().clamp_min(1e-6)

    started = time.time()
    for step in range(1, args.warmup + 1):
        z = torch.randn(args.batch, latent, device=device)
        target = torch.tanh(z @ mapping.T)
        sdf_c, col_c = model.coefficients(z)
        loss = F.mse_loss(torch.cat([sdf_c, col_c], dim=1), target)
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
        if step % 100 == 0 or step == args.warmup:
            print(
                f"warmup {step}/{args.warmup} mse {loss.item():.5f}",
                flush=True,
            )

    for step in range(1, args.steps + 1):
        z = torch.randn(args.batch, latent, device=device)
        sdf_c, col_c = model.coefficients(z)
        fake = torch.cat([sdf_c, col_c], dim=1)
        real_batch = real_coeff[torch.randint(0, len(real_coeff), (args.batch,))]
        d_loss = bce(critic(real_batch), torch.full((args.batch, 1), 0.9)) + bce(
            critic(fake.detach()), torch.zeros(args.batch, 1)
        )
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        z = torch.randn(args.batch, latent, device=device)
        target = torch.tanh(z @ mapping.T)
        sdf_c, col_c = model.coefficients(z)
        fake = torch.cat([sdf_c, col_c], dim=1)
        g_loss = bce(critic(fake), torch.ones(args.batch, 1))
        mean_term = (((fake.mean(0) - real_mean) / real_std) ** 2).mean()
        var_term = (
            ((fake.var(0, unbiased=False) - real_var) / real_var) ** 2
        ).mean()
        anchor = F.mse_loss(fake, target)
        g_loss = (
            g_loss + args.moment * (mean_term + var_term) + args.anchor * anchor
        )
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()
        if step % 100 == 0 or step == args.steps:
            print(
                f"step {step}/{args.steps} d {d_loss.item():.3f} "
                f"g {g_loss.item():.3f} anchor {anchor.item():.5f} "
                f"{time.time() - started:.0f}s",
                flush=True,
            )

    archive = np.load(args.data)
    real_sdf = torch.from_numpy(
        archive["sdf"].astype(np.float32).reshape(len(archive["sdf"]), -1)
    )
    real_occ = (real_sdf < 0).float()
    metrics = evaluate(model, real_coeff, real_occ)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "pca",
            "state_dict": model.state_dict(),
            "config": {
                "latent": latent,
                "hidden": args.hidden,
                "rank_sdf": args.rank_sdf,
                "rank_colour": args.rank_colour,
                "resolution": 64,
                "colour_resolution": 32,
                "activation": "relu",
            },
            "training": {
                "method": "structured-pca-gan",
                "warmup": args.warmup,
                "steps": args.steps,
                "anchor": args.anchor,
                "moment": args.moment,
                "seed": args.seed,
                "metrics": metrics,
            },
        },
        args.checkpoint,
    )
    print(f"wrote {args.checkpoint}", flush=True)


if __name__ == "__main__":
    main()
