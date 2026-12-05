#!/usr/bin/env python3
"""Distill a pretrained 3D-GAN teacher's latent into a small student.

The teacher (EG3D AFHQ cats) is sampled as a 64^3 density grid.  We turn each
grid into a solid, truncated SDF, fit a PCA basis over the training shapes, and
then learn a paired map

    teacher latent  ->  SDF PCA coefficients

with either an MLP or the soft-trie generator used elsewhere in this repo.

Unlike the GAN experiments, this is supervised distillation: every teacher
latent comes with its own target coefficients, so there is no critic, moment
matching, or Gaussian latent mapping.  The latent *is* the teacher's latent
(``z``, the first StyleGAN ``w`` layer, the flattened ``w``, or a PCA of ``w``).

Example:

    python training/distill_teacher.py \
        --data data/cats_teacher.npz --latent-key wflat \
        --rank 32 --seeds 1 2 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _path in (HERE, Path.cwd(), Path("/content"), Path("/content/work")):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiment_soft_trie import (  # noqa: E402
    SoftTrieGenerator,
    contact_sheet,
    occupancy_iou,
)


# ---------------------------------------------------------------------------
# Data and PCA
# ---------------------------------------------------------------------------


def load_archive(path: Path) -> dict[str, np.ndarray]:
    """Load one npz or every shard_*.npz in a directory."""
    if path.is_dir():
        files = sorted(path.glob("shard_*.npz"))
        if not files:
            raise SystemExit(f"no shard_*.npz in {path}")
        parts = [np.load(file) for file in files]
        keys = set(parts[0].files)
        for part in parts[1:]:
            keys &= set(part.files)
        data = {key: np.concatenate([part[key] for part in parts]) for key in keys}
    else:
        archive = np.load(path)
        data = {key: archive[key] for key in archive.files}
    if "sdf" not in data:
        raise SystemExit("dataset needs an 'sdf' array")
    return data


def fit_sdf_pca(
    sdf: np.ndarray, train_idx: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """PCA over training shapes, with coefficients scaled to [-1, 1]."""
    count = len(sdf)
    flat = torch.from_numpy(sdf.reshape(count, -1).astype(np.float32))
    train = flat[torch.as_tensor(train_idx, dtype=torch.long)]
    mean = train.mean(dim=0)
    centered = train - mean
    gram = centered @ centered.T
    values, vectors = torch.linalg.eigh(gram)
    order = torch.argsort(values, descending=True)
    values = values[order].clamp_min(0.0)
    vectors = vectors[:, order]
    positive = int((values > 1e-8).sum())
    total_variance = float(values.sum())
    rank = max(1, min(rank, positive, len(train_idx) - 1))
    selected = values[:rank]
    values = selected
    vectors = vectors[:, :rank]
    components = (centered.T @ vectors) / torch.sqrt(values).clamp_min(1e-8)
    coefficients = (flat - mean) @ components
    largest = coefficients.abs().max(dim=0).values
    largest[largest < 1e-8] = 1.0
    basis = (components * largest).T
    coefficients = coefficients / largest
    info = {
        "rank": int(rank),
        "explained": float(selected.sum() / max(total_variance, 1e-12)),
        "mean_abs_coefficient": float(coefficients.abs().mean()),
        "total_variance": total_variance,
    }
    return (
        mean.numpy().astype(np.float32),
        basis.numpy().astype(np.float32),
        coefficients.numpy().astype(np.float32),
        info,
    )


def build_latents(
    archive: dict[str, np.ndarray],
    key: str,
    train_idx: np.ndarray,
    pca_dim: int,
) -> tuple[np.ndarray, dict]:
    """Returns standardized latents and the metadata needed to reproduce them."""
    if key == "z":
        raw = archive["z"].astype(np.float32)
        meta = {"kind": "z"}
    elif key == "w0":
        raw = archive["w"][:, 0, :].astype(np.float32)
        meta = {"kind": "w0"}
    elif key == "wmean":
        raw = archive["w"].mean(axis=1).astype(np.float32)
        meta = {"kind": "wmean"}
    elif key == "wflat":
        raw = archive["w"].reshape(len(archive["w"]), -1).astype(np.float32)
        meta = {"kind": "wflat", "layers": int(archive["w"].shape[1])}
    elif key == "wpca":
        full = archive["w"].reshape(len(archive["w"]), -1).astype(np.float32)
        train = torch.from_numpy(full[train_idx])
        mean = train.mean(dim=0)
        centered = train - mean
        # Economy SVD: samples x dims -> at most len(train) components.
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        dim = min(pca_dim, vh.shape[0])
        components = vh[:dim]
        raw = ((torch.from_numpy(full) - mean) @ components.T).numpy()
        meta = {
            "kind": "wpca",
            "layers": int(archive["w"].shape[1]),
            "pca_dim": int(dim),
            "mean": mean.numpy().astype(np.float32),
            "components": components.numpy().astype(np.float32),
        }
    else:
        raise SystemExit(f"unknown latent key {key}")

    train = raw[train_idx]
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-6] = 1.0
    latents = np.clip((raw - mean) / std, -6.0, 6.0).astype(np.float32)
    meta = {**meta, "mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return latents, meta


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class Config:
    name: str
    kind: str = "mlp"  # mlp | linear | trie
    hidden: int = 64
    layers: int = 2
    depth: int = 3
    beta: float = 2.5
    leaf_mode: str = "shared"
    expert_activation: str = "none"
    bound: str = "none"
    residual: bool = False
    balance_lambda: float = 0.0
    g_lr: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 3000
    batch: int = 64

    def build(self, latent: int, out_dim: int) -> nn.Module:
        if self.kind == "linear":
            return nn.Linear(latent, out_dim)
        if self.kind == "mlp":
            layers: list[nn.Module] = []
            width = latent
            for _ in range(self.layers):
                layers += [nn.Linear(width, self.hidden), nn.ReLU()]
                width = self.hidden
            layers.append(nn.Linear(width, out_dim))
            return nn.Sequential(*layers)
        return SoftTrieGenerator(
            latent=latent,
            out_dim=out_dim,
            depth=self.depth,
            beta=self.beta,
            leaf_mode=self.leaf_mode,
            bound=self.bound,
            expert_activation=self.expert_activation,
            residual=self.residual,
            balance_lambda=self.balance_lambda,
        )


def default_configs() -> list[Config]:
    return [
        Config("linear", kind="linear"),
        Config("mlp-h32", hidden=32),
        Config("mlp-h64", hidden=64),
        Config("mlp-h128", hidden=128),
        Config("trie-shared-d2", kind="trie", depth=2, leaf_mode="shared"),
        Config("trie-shared-d3", kind="trie", depth=3, leaf_mode="shared"),
        Config("trie-shared-d4", kind="trie", depth=4, leaf_mode="shared"),
        Config("trie-linear-d2", kind="trie", depth=2, leaf_mode="linear"),
        Config("trie-linear-d3", kind="trie", depth=3, leaf_mode="linear"),
        Config(
            "trie-linear-d3-residual",
            kind="trie",
            depth=3,
            leaf_mode="linear",
            residual=True,
        ),
        Config("trie-static-d3", kind="trie", depth=3, leaf_mode="static"),
        Config("trie-static-d4", kind="trie", depth=4, leaf_mode="static"),
        Config("trie-static-d5", kind="trie", depth=5, leaf_mode="static"),
        Config("trie-static-d6", kind="trie", depth=6, leaf_mode="static"),
        Config(
            "trie-static-d4-residual",
            kind="trie",
            depth=4,
            leaf_mode="static",
            residual=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    cfg: Config,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    model = cfg.build(train_x.shape[1], train_y.shape[1]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.g_lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    started = time.time()

    for step in range(1, cfg.steps + 1):
        model.train()
        index = torch.randint(0, len(train_x), (min(cfg.batch, len(train_x)),), device=device)
        prediction = model(train_x[index])
        loss = F.mse_loss(prediction, train_y[index])
        if cfg.kind == "trie":
            _, p_node, p_route, _ = model(train_x[index], return_aux=True)
            loss = loss + model.balance_loss(p_node, p_route)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()

        if step % 100 == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                val_pred = model(val_x)
                val_mse = float(F.mse_loss(val_pred, val_y))
            if val_mse < best_val:
                best_val = val_mse
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            if step % 500 == 0 or step == cfg.steps:
                print(
                    f"  [{cfg.name} seed {seed}] {step}/{cfg.steps} "
                    f"train {float(loss.detach()):.5f} val {val_mse:.5f} "
                    f"{time.time()-started:.0f}s",
                    flush=True,
                )

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "best_val_mse": best_val,
        "trainable_params": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "seconds": round(time.time() - started, 1),
    }
    return model, info


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 256) -> torch.Tensor:
    outputs = []
    for start in range(0, len(x), batch):
        outputs.append(model(x[start : start + batch]))
    return torch.cat(outputs, 0)


def reconstruct(
    coefficients: torch.Tensor,
    basis: torch.Tensor,
    mean: torch.Tensor,
) -> torch.Tensor:
    return coefficients @ basis + mean


def evaluate_prediction(
    prediction: torch.Tensor,
    coefficients: torch.Tensor,
    sdf_real: torch.Tensor,
    basis: torch.Tensor,
    mean: torch.Tensor,
    max_pairs: int = 64,
) -> dict:
    recon = reconstruct(prediction, basis, mean)
    real = sdf_real.reshape(len(sdf_real), -1)
    gen_occ = (recon < 0).float()
    real_occ = (real < 0).float()
    iou = occupancy_iou(gen_occ, real_occ)
    paired = iou.diagonal() if iou.shape[0] == iou.shape[1] else None
    n = min(max_pairs, len(gen_occ))
    pair = occupancy_iou(gen_occ[:n], gen_occ[:n])
    upper = pair[torch.triu(torch.ones_like(pair), diagonal=1) > 0]
    ceiling = reconstruct(coefficients, basis, mean)
    ceiling_iou = occupancy_iou((ceiling < 0).float(), real_occ).diagonal()
    return {
        "coefficient_mse": float(F.mse_loss(prediction, coefficients)),
        "paired_iou_mean": float(paired.mean()) if paired is not None else float("nan"),
        "paired_iou_min": float(paired.min()) if paired is not None else float("nan"),
        "nearest_real_iou": float(iou.max(dim=1).values.mean()),
        "sdf_mse": float(F.mse_loss(recon, real)),
        "inside_fraction": float(gen_occ.mean()),
        "inside_fraction_std": float(gen_occ.mean(dim=1).std()),
        "pair_iou": float(upper.mean()) if len(upper) else float("nan"),
        "pca_ceiling_iou": float(ceiling_iou.mean()),
        "pca_ceiling_mse": float(F.mse_loss(ceiling, real)),
    }


def evaluate(
    model: nn.Module,
    latents: torch.Tensor,
    coefficients: torch.Tensor,
    sdf_real: torch.Tensor,
    basis: torch.Tensor,
    mean: torch.Tensor,
    max_pairs: int = 64,
) -> dict:
    return evaluate_prediction(
        predict(model, latents), coefficients, sdf_real, basis, mean, max_pairs
    )


def latent_influence(
    model: nn.Module, latents: torch.Tensor, top: int = 32
) -> dict:
    """Mean absolute Jacobian per latent dimension, for the UI sliders."""
    x = latents.detach().clone().requires_grad_(True)
    output = model(x)
    total = torch.zeros(x.shape[1], device=x.device)
    for index in range(output.shape[1]):
        grad = torch.autograd.grad(
            output[:, index].sum(), x, retain_graph=True, create_graph=False
        )[0]
        total += grad.abs().mean(dim=0)
    values, indices = torch.topk(total, min(top, len(total)))
    return {
        "indices": indices.detach().cpu().tolist(),
        "values": values.detach().cpu().tolist(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=root / ".scratch" / "distill_teacher")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--latent-key",
        choices=["z", "w0", "wmean", "wflat", "wpca"],
        default="wflat",
    )
    parser.add_argument("--latent-pca", type=int, default=64)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--val-count", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--configs", type=str, nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--no-samples", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)

    archive = load_archive(args.data)
    sdf = archive["sdf"].astype(np.float32)
    count = len(sdf)
    print(f"{count} teacher shapes, {sdf.shape[1:]}", flush=True)

    if args.quick:
        args.seeds = args.seeds[:1]
        args.steps = args.steps or 60
        args.rank = min(args.rank, 8)

    # Deterministic held-out split: every fifth shape, capped at val-count.
    val_idx = np.arange(4, count, 5, dtype=np.int64)
    if len(val_idx) > args.val_count:
        val_idx = val_idx[:: max(1, len(val_idx) // args.val_count)][: args.val_count]
    train_idx = np.setdiff1d(np.arange(count), val_idx)
    print(f"train {len(train_idx)} / val {len(val_idx)}", flush=True)

    sdf_mean, sdf_basis, sdf_coeff, pca_info = fit_sdf_pca(
        sdf, train_idx, args.rank
    )
    rank = sdf_basis.shape[0]
    print(f"SDF PCA rank {rank}, explained {pca_info['explained']:.3f}", flush=True)

    latents, latent_meta = build_latents(
        archive, args.latent_key, train_idx, args.latent_pca
    )
    print(f"latents {latents.shape} from {args.latent_key}", flush=True)

    coefficients = torch.from_numpy(sdf_coeff).to(device)
    latents_t = torch.from_numpy(latents).to(device)
    sdf_t = torch.from_numpy(sdf).to(device)
    basis_t = torch.from_numpy(sdf_basis).to(device)
    mean_t = torch.from_numpy(sdf_mean).to(device)

    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    train_x, train_y = latents_t[train_idx_t], coefficients[train_idx_t]
    val_x, val_y = latents_t[val_idx_t], coefficients[val_idx_t]

    ceiling = evaluate_prediction(
        val_y, val_y, sdf_t[val_idx_t], basis_t, mean_t
    )
    print(
        f"PCA ceiling: paired IoU {ceiling['pca_ceiling_iou']:.3f}, "
        f"MSE {ceiling['pca_ceiling_mse']:.5f}",
        flush=True,
    )

    configs = default_configs()
    if args.configs:
        wanted = set(args.configs)
        configs = [cfg for cfg in configs if cfg.name in wanted]
        missing = wanted - {cfg.name for cfg in configs}
        if missing:
            raise SystemExit(f"unknown configs: {sorted(missing)}")
    for cfg in configs:
        if args.steps is not None:
            cfg.steps = args.steps
        if args.batch is not None:
            cfg.batch = args.batch

    results = {
        "data": str(args.data),
        "count": count,
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "latent_key": args.latent_key,
        "latent_shape": list(latents.shape),
        "rank": int(rank),
        "pca": pca_info,
        "pca_ceiling": ceiling,
        "val_indices": val_idx.tolist(),
        "latent_meta": {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in latent_meta.items()
        },
        "runs": [],
    }

    for cfg in configs:
        for seed in args.seeds:
            print(f"\n=== {cfg.name} seed {seed} ===", flush=True)
            model, info = train_model(
                cfg, train_x, train_y, val_x, val_y, seed, device
            )
            metrics = evaluate(
                model, val_x, val_y, sdf_t[val_idx_t], basis_t, mean_t
            )
            run = {
                "config": asdict(cfg),
                "seed": seed,
                "train": info,
                "metrics": metrics,
                "influence": latent_influence(model, train_x, top=32),
            }
            results["runs"].append(run)
            print(
                f"  -> IoU {metrics['paired_iou_mean']:.3f} "
                f"(pca {metrics['pca_ceiling_iou']:.3f}) "
                f"MSE {metrics['coefficient_mse']:.4f} "
                f"vol {metrics['inside_fraction']:.3f} "
                f"pair {metrics['pair_iou']:.3f} "
                f"params {info['trainable_params']}",
                flush=True,
            )
            if args.save_models:
                torch.save(
                    {
                        "config": asdict(cfg),
                        "state_dict": model.state_dict(),
                        "sdf_mean": sdf_mean,
                        "sdf_basis": sdf_basis,
                        "latent_meta": latent_meta,
                        "rank": int(rank),
                    },
                    args.out / f"model_{cfg.name}_seed{seed}.pt",
                )
            with open(args.out / "results.json", "w") as handle:
                json.dump(results, handle, indent=2)

    # Summary averaged over seeds.
    groups: dict[str, list[dict]] = {}
    for run in results["runs"]:
        groups.setdefault(run["config"]["name"], []).append(run)
    print("\n=== summary (mean over seeds) ===", flush=True)
    print(
        f"{'config':24s} {'IoU':>6s} {'pca':>6s} {'coefMSE':>8s} "
        f"{'vol':>6s} {'pair':>6s} {'params':>8s}"
    )
    summary = {}
    for name, runs in groups.items():
        def mean(path: list[str]) -> float:
            values = []
            for run in runs:
                value = run["metrics"]
                for key in path:
                    value = value[key]
                values.append(float(value))
            return float(np.mean(values))

        row = {
            "n": len(runs),
            "paired_iou": mean(["paired_iou_mean"]),
            "pca_ceiling_iou": mean(["pca_ceiling_iou"]),
            "coefficient_mse": mean(["coefficient_mse"]),
            "inside_fraction": mean(["inside_fraction"]),
            "pair_iou": mean(["pair_iou"]),
            "params": runs[0]["train"]["trainable_params"],
        }
        summary[name] = row
        print(
            f"{name:24s} {row['paired_iou']:6.3f} {row['pca_ceiling_iou']:6.3f} "
            f"{row['coefficient_mse']:8.4f} {row['inside_fraction']:6.3f} "
            f"{row['pair_iou']:6.3f} {row['params']:8d}"
        )
    results["summary"] = summary
    with open(args.out / "results.json", "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {args.out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
