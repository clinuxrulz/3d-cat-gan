#!/usr/bin/env python3
"""Soft trie vs. MLP as the generator in the PCA-coefficient cat GAN.

The shipped generator is a small MLP over 34 PCA coefficients:

    z (128) -> 128 ReLU -> 128 ReLU -> {24 tanh, 10 tanh}

This experiment keeps the frozen PCA decoder, the critic, the latent
distribution, the supervised warm-up and the adversarial/moment objective
exactly as they are, and swaps only the generator trunk for a differentiable
soft trie:

    internal node i:  p_i = sigmoid(beta * (w_i . z + b_i))
    leaf expert l:    q_l(z) = tanh(theta_l)          (static)
                      q_l(z) = tanh(A_l z + c_l)      (linear)
    output:           sum_l P_l q_l

so the output is a probability-weighted mixture of leaf experts, just like the
soft-trie demo, but in 34 dimensions instead of a 2D classifier.

The script trains several configurations with multiple seeds, then reports

  * coefficient-distribution distance to the 30 real cats,
  * mode coverage / precision in coefficient space,
  * decoded 64^3 SDF quality: nearest-real-cat IoU and SDF MSE,
  * the PCA reconstruction ceiling (what a perfect coefficient generator can do),
  * parameter counts and leaf usage.

It can also write occupancy contact sheets so the result can be inspected by eye.

Typical usage:

    python training/experiment_soft_trie.py --device cuda --seeds 1 2 3
    python training/experiment_soft_trie.py --quick --device cpu

On Colab, upload `data/cats64.npz`, `training/train_pca_gan.py` and
`training/export_checkpoint.py`, then run this file with `--data`/`--out`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Make both `python training/experiment_soft_trie.py` and `colab exec -f ...`
# able to import the sibling training modules.
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _path in (HERE, Path.cwd(), Path("/content")):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from train_pca_gan import (  # noqa: E402
    CoefficientCritic,
    PcaGenerator,
    gaussian_mapping,
    load_coefficients,
)


# ---------------------------------------------------------------------------
# Soft trie generator
# ---------------------------------------------------------------------------


class SoftTrieGenerator(nn.Module):
    """A differentiable binary tree of hyperplane gates with leaf experts.

    The layout matches the JavaScript demo: internal nodes are 1..M in a
    complete binary tree, leaves are M+1..2M+1.  `P[:, i]` is the probability
    that a sample reaches node i.  A leaf expert returns an `out_dim` vector.
    """

    def __init__(
        self,
        latent: int,
        out_dim: int,
        depth: int,
        beta: float = 2.5,
        leaf_mode: str = "static",
        bound: str = "leaf",
        expert_activation: str = "tanh",
        gate_mode: str = "hyperplane",
        path_proj: bool = False,
        residual: bool = False,
        balance_lambda: float = 0.02,
        leaf_balance_lambda: float = 0.0,
        gate_scale: float = 1.2,
        leaf_scale: float = 0.6,
    ) -> None:
        super().__init__()
        if leaf_mode not in ("static", "linear", "shared"):
            raise ValueError(f"unknown leaf_mode {leaf_mode}")
        if bound not in ("leaf", "output", "none"):
            raise ValueError(f"unknown bound {bound}")
        if expert_activation not in ("tanh", "relu", "leaky_relu", "none"):
            raise ValueError(f"unknown expert_activation {expert_activation}")
        if gate_mode not in ("hyperplane", "path"):
            raise ValueError(f"unknown gate_mode {gate_mode}")

        self.latent = latent
        self.out_dim = out_dim
        self.depth = depth
        self.beta = beta
        self.leaf_mode = leaf_mode
        self.bound = bound
        self.expert_activation = expert_activation
        self.gate_mode = gate_mode
        self.path_proj = path_proj
        self.residual = residual
        self.balance_lambda = balance_lambda
        self.leaf_balance_lambda = leaf_balance_lambda

        self.num_internal = (1 << depth) - 1
        self.num_leaves = 1 << depth
        self.total_nodes = self.num_internal + self.num_leaves

        # Index 0 is unused, so gates can be indexed by the demo's node ids.
        if gate_mode == "hyperplane":
            self.gate_w = nn.Parameter(
                torch.randn(self.num_internal + 1, latent)
                * (gate_scale / math.sqrt(max(1, latent)))
            )
            self.gate_b = nn.Parameter(
                torch.randn(self.num_internal + 1) * 0.45
            )
            self.register_parameter("path_scale", None)
            self.register_parameter("path_w", None)
        else:
            # Latent-as-path: gate at depth d reads latent coordinate d.
            # A per-node bias gives each node its own threshold.
            self.gate_b = nn.Parameter(torch.zeros(self.num_internal + 1))
            self.path_scale = nn.Parameter(torch.ones(depth))
            if path_proj:
                self.path_w = nn.Parameter(
                    torch.randn(depth, latent)
                    * (gate_scale / math.sqrt(max(1, latent)))
                )
            else:
                self.register_parameter("path_w", None)
            self.register_parameter("gate_w", None)

        if leaf_mode == "static":
            self.leaf_theta = nn.Parameter(
                torch.randn(self.num_leaves, out_dim) * leaf_scale
            )
        elif leaf_mode == "linear":
            self.leaf_w = nn.Parameter(
                torch.randn(self.num_leaves, out_dim, latent)
                * (gate_scale / math.sqrt(max(1, latent)))
            )
            self.leaf_b = nn.Parameter(torch.randn(self.num_leaves, out_dim) * 0.1)
        else:
            # One shared linear map plus a per-leaf bias.  This can represent
            # the linear warm-up target exactly (all biases zero) while the
            # gates still add a piecewise-nonlinear correction.
            self.shared_w = nn.Parameter(
                torch.randn(out_dim, latent)
                * (gate_scale / math.sqrt(max(1, latent)))
            )
            self.leaf_b = nn.Parameter(torch.randn(self.num_leaves, out_dim) * 0.1)

        # A ReLU expert alone cannot produce the negative coefficients that
        # the PCA data contains, so give it a learnable output bias.
        if self.expert_activation == "relu":
            self.leaf_out_bias = nn.Parameter(
                torch.zeros(self.num_leaves, out_dim)
            )
        else:
            self.register_parameter("leaf_out_bias", None)

        # A smooth linear path from z to the coefficients, added to the leaf
        # mixture.  This lets the model interpolate between prototypes instead
        # of only selecting one, which is what the small-data runs need.
        if residual:
            self.residual_w = nn.Parameter(
                torch.randn(out_dim, latent)
                * (gate_scale / math.sqrt(max(1, latent)))
            )
            self.residual_b = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter("residual_w", None)
            self.register_parameter("residual_b", None)

    def _activate(self, values: torch.Tensor) -> torch.Tensor:
        if self.expert_activation == "tanh":
            return torch.tanh(values)
        if self.expert_activation == "relu":
            return torch.relu(values)
        if self.expert_activation == "leaky_relu":
            return torch.nn.functional.leaky_relu(values, 0.2)
        return values

    def _leaf_values(self, z: torch.Tensor) -> torch.Tensor:
        """(N, L, out_dim) leaf expert outputs."""
        if self.leaf_mode == "static":
            values = self._activate(self.leaf_theta)  # (L, out_dim)
            values = values.unsqueeze(0).expand(z.shape[0], -1, -1)
        elif self.leaf_mode == "linear":
            values = self._activate(
                torch.einsum("nk,lok->nlo", z, self.leaf_w) + self.leaf_b
            )
        else:
            # Shared linear projection, per-leaf bias.
            base = z @ self.shared_w.T  # (N, out_dim)
            values = self._activate(base.unsqueeze(1) + self.leaf_b.unsqueeze(0))
        if self.leaf_out_bias is not None:
            values = values + self.leaf_out_bias.unsqueeze(0)
        return values

    def forward(
        self, z: torch.Tensor, hard: bool = False, return_aux: bool = False
    ):
        """Return coefficients, and optionally (p_node, P, leaf_values)."""
        n = z.shape[0]
        m = self.num_internal
        l = self.num_leaves

        # Build routing probabilities in lists.  Writing into slices of one
        # tensor with autograd enabled bumps the tensor's version counter and
        # can invalidate slices saved for backward, so avoid in-place writes.
        p_node_list = [None] * (m + 1)
        p_route_list = [None] * (self.total_nodes + 1)
        p_route_list[0] = z.new_zeros(n)
        p_route_list[1] = z.new_ones(n)

        path_logits = None
        if self.gate_mode == "path":
            if self.path_w is not None:
                path_logits = z @ self.path_w.T
            else:
                path_logits = z[:, : self.depth]

        for i in range(1, m + 1):
            if path_logits is not None:
                level = i.bit_length() - 1
                logit = (
                    self.path_scale[level] * path_logits[:, level]
                    + self.gate_b[i]
                )
            else:
                logit = z @ self.gate_w[i] + self.gate_b[i]
            p = torch.sigmoid(self.beta * logit)
            p_node_list[i] = p
            if hard:
                go_right = (p >= 0.5).to(z.dtype)
                p_route_list[2 * i] = p_route_list[i] * (1.0 - go_right)
                p_route_list[2 * i + 1] = p_route_list[i] * go_right
            else:
                p_route_list[2 * i] = p_route_list[i] * (1.0 - p)
                p_route_list[2 * i + 1] = p_route_list[i] * p

        p_node = torch.stack(
            [z.new_zeros(n)] + p_node_list[1:], dim=1
        )  # (N, M+1), index 0 unused
        p_route = torch.stack(p_route_list, dim=1)  # (N, total+1)

        leaf_values = self._leaf_values(z)  # (N, L, out_dim)

        # Convex mixture of leaf experts, as in the demo.
        weights = p_route[:, m + 1 : m + 1 + l]  # (N, L)
        mixture = torch.einsum("nl,nlo->no", weights, leaf_values)
        if self.residual_w is not None:
            mixture = mixture + z @ self.residual_w.T + self.residual_b
        if self.bound == "output":
            output = torch.tanh(mixture)
        else:
            output = mixture

        if return_aux:
            return output, p_node, p_route, leaf_values
        return output

    def coefficients(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)

    def balance_loss(
        self, p_node: torch.Tensor, p_route: torch.Tensor
    ) -> torch.Tensor:
        """Encourage each internal node to route roughly 50/50.

        This is the demo's balance regularizer expressed as a differentiable
        loss: alpha_i is the traffic-weighted average right-route probability,
        and we penalize (alpha_i - 0.5)^2 with a depth decay.
        """
        if self.balance_lambda <= 0 and self.leaf_balance_lambda <= 0:
            return p_node.new_zeros(())
        loss = p_node.new_zeros(())
        eps = 1e-7
        for i in range(1, self.num_internal + 1):
            traffic = p_route[:, i]
            alpha = (traffic * p_node[:, i]).sum() / (traffic.sum() + eps)
            depth = int(math.floor(math.log2(i)))
            lam = self.balance_lambda * (0.5**depth)
            loss = loss + lam * (alpha - 0.5) ** 2
        if self.leaf_balance_lambda > 0:
            # Node balance can still leave correlated gates that collapse onto
            # a handful of leaves, so penalise leaf usage directly.
            leaf_weights = p_route[:, self.num_internal + 1 :].mean(0)
            uniform = 1.0 / self.num_leaves
            loss = loss + self.leaf_balance_lambda * (
                (leaf_weights - uniform) ** 2
            ).sum()
        return loss

    @torch.no_grad()
    def leaf_usage(self, z: torch.Tensor) -> dict:
        _, _, p_route, _ = self.forward(z, return_aux=True)
        weights = p_route[:, self.num_internal + 1 :].mean(0)
        probs = weights.clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum())
        return {
            "leaf_entropy": entropy,
            "leaf_entropy_norm": entropy / math.log(self.num_leaves),
            "active_leaves": int((weights > 1.0 / self.num_leaves).sum()),
            "max_leaf_share": float(weights.max()),
            "min_leaf_share": float(weights.min()),
        }

    @torch.no_grad()
    def leaf_prototypes(self) -> torch.Tensor | None:
        """(L, out_dim) leaf outputs, for static leaves only.

        In path mode this is the tree's address space: leaf index is the
        path through the tree, so the sheet is literally the set of modes
        the latent can address.
        """
        if self.leaf_mode != "static":
            return None
        values = self._activate(self.leaf_theta)
        if self.leaf_out_bias is not None:
            values = values + self.leaf_out_bias
        return values


class MlpGenerator(PcaGenerator):
    """The shipped MLP, with a configurable output-head activation."""

    def __init__(
        self,
        latent: int,
        hidden: int,
        rank_sdf: int,
        rank_colour: int,
        resolution: int,
        colour_resolution: int,
        activation: str = "relu",
        head_activation: str = "tanh",
    ) -> None:
        super().__init__(
            latent=latent,
            hidden=hidden,
            rank_sdf=rank_sdf,
            rank_colour=rank_colour,
            resolution=resolution,
            colour_resolution=colour_resolution,
            activation=activation,
        )

        def make_activation() -> nn.Module:
            if head_activation == "tanh":
                return nn.Tanh()
            if head_activation == "relu":
                return nn.ReLU()
            if head_activation == "leaky_relu":
                return nn.LeakyReLU(0.2)
            if head_activation == "none":
                return nn.Identity()
            raise ValueError(f"unknown head_activation {head_activation}")

        self.sdf_basis = nn.Sequential(
            nn.Linear(hidden, rank_sdf), make_activation()
        )
        self.colour_basis = nn.Sequential(
            nn.Linear(hidden, rank_colour), make_activation()
        )
        self.sdf_activation = head_activation
        self.colour_activation = head_activation


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------


@dataclass
class Config:
    name: str
    kind: str  # "mlp" or "trie"
    hidden: int = 128
    activation: str = "relu"
    head_activation: str = "tanh"
    rank_sdf: int = 24
    rank_colour: int = 10
    depth: int = 0
    beta: float = 2.5
    leaf_mode: str = "static"
    bound: str = "leaf"
    expert_activation: str = "tanh"
    gate_mode: str = "hyperplane"
    path_proj: bool = False
    residual: bool = False
    balance_lambda: float = 0.02
    leaf_balance_lambda: float = 0.0
    g_lr: float = 2e-4
    d_lr: float = 4e-4
    critic_hidden: int = 128
    moment_weight: float = 4.0
    warmup: int = 1200
    steps: int = 2500
    batch: int = 16
    label_smooth: float = 0.9
    note: str = ""

    def build(self, latent: int, out_dim: int) -> nn.Module:
        if self.kind == "mlp":
            return MlpGenerator(
                latent=latent,
                hidden=self.hidden,
                rank_sdf=self.rank_sdf,
                rank_colour=self.rank_colour,
                resolution=64,
                colour_resolution=32,
                activation=self.activation,
                head_activation=self.head_activation,
            )
        return SoftTrieGenerator(
            latent=latent,
            out_dim=out_dim,
            depth=self.depth,
            beta=self.beta,
            leaf_mode=self.leaf_mode,
            bound=self.bound,
            expert_activation=self.expert_activation,
            gate_mode=self.gate_mode,
            path_proj=self.path_proj,
            residual=self.residual,
            balance_lambda=self.balance_lambda,
            leaf_balance_lambda=self.leaf_balance_lambda,
        )

    def generator_coefficients(
        self, model: nn.Module, z: torch.Tensor
    ) -> torch.Tensor:
        if self.kind == "mlp":
            sdf, colour = model.coefficients(z)
            return torch.cat([sdf, colour], dim=1)
        return model.coefficients(z)


def default_configs() -> list[Config]:
    """A broad first pass: MLP baseline, static tries, linear tries."""
    configs = [
        Config("mlp-h128", "mlp", hidden=128, note="shipped architecture"),
        Config(
            "mlp-h128-headnone",
            "mlp",
            hidden=128,
            head_activation="none",
            note="linear heads, no tanh saturation",
        ),
        Config(
            "mlp-h128-headleaky",
            "mlp",
            hidden=128,
            head_activation="leaky_relu",
            note="leaky ReLU heads",
        ),
        Config(
            "mlp-h128-headrelu",
            "mlp",
            hidden=128,
            head_activation="relu",
            note="plain ReLU heads (cannot output negative coefficients)",
        ),
        Config("mlp-h32", "mlp", hidden=32, note="smaller MLP"),
        Config("trie-static-d3", "trie", depth=3, leaf_mode="static"),
        Config("trie-static-d4", "trie", depth=4, leaf_mode="static"),
        Config("trie-static-d5", "trie", depth=5, leaf_mode="static"),
        Config("trie-static-d6", "trie", depth=6, leaf_mode="static"),
        Config("trie-linear-d2", "trie", depth=2, leaf_mode="linear"),
        Config("trie-linear-d3", "trie", depth=3, leaf_mode="linear"),
        Config(
            "trie-static-d5-lr1e-3",
            "trie",
            depth=5,
            leaf_mode="static",
            g_lr=1e-3,
            note="higher generator lr",
        ),
        Config(
            "trie-static-d5-lr3e-3",
            "trie",
            depth=5,
            leaf_mode="static",
            g_lr=3e-3,
            note="much higher generator lr",
        ),
        Config(
            "trie-static-d6-lr1e-3",
            "trie",
            depth=6,
            leaf_mode="static",
            g_lr=1e-3,
            note="more leaves, higher lr",
        ),
        Config(
            "trie-static-d5-b1",
            "trie",
            depth=5,
            leaf_mode="static",
            beta=1.0,
            note="softer gates",
        ),
        Config(
            "trie-static-d5-b4",
            "trie",
            depth=5,
            leaf_mode="static",
            beta=4.0,
            note="sharper gates",
        ),
        Config(
            "trie-static-d5-reg0",
            "trie",
            depth=5,
            leaf_mode="static",
            balance_lambda=0.0,
            note="no balance regularizer",
        ),
        Config(
            "trie-linear-d3-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="linear",
            g_lr=1e-3,
        ),
        Config(
            "trie-linear-d3-lr3e-3",
            "trie",
            depth=3,
            leaf_mode="linear",
            g_lr=3e-3,
        ),
        Config("trie-shared-d2", "trie", depth=2, leaf_mode="shared"),
        Config("trie-shared-d3", "trie", depth=3, leaf_mode="shared"),
        Config("trie-shared-d4", "trie", depth=4, leaf_mode="shared"),
        Config("trie-shared-d5", "trie", depth=5, leaf_mode="shared"),
        Config(
            "trie-shared-d3-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="shared",
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d4-lr1e-3",
            "trie",
            depth=4,
            leaf_mode="shared",
            g_lr=1e-3,
        ),
        # No-tanh variants: linear or ReLU leaf experts, no final saturation.
        Config(
            "trie-static-d5-none",
            "trie",
            depth=5,
            leaf_mode="static",
            expert_activation="none",
            bound="none",
            note="unbounded static leaves",
        ),
        Config(
            "trie-static-d5-relu",
            "trie",
            depth=5,
            leaf_mode="static",
            expert_activation="relu",
            bound="none",
            note="ReLU static leaves + output bias",
        ),
        Config(
            "trie-linear-d3-none",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="none",
            bound="none",
            note="linear leaf experts, no saturation",
        ),
        Config(
            "trie-linear-d3-relu",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="relu",
            bound="none",
            note="ReLU leaf experts + output bias",
        ),
        Config(
            "trie-linear-d3-none-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="none",
            bound="none",
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d3-none",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="none",
            bound="none",
            note="shared linear map + leaf biases, no saturation",
        ),
        Config(
            "trie-shared-d3-relu",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="relu",
            bound="none",
            note="shared linear map + ReLU leaf biases",
        ),
        Config(
            "trie-shared-d3-none-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="none",
            bound="none",
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d4-none-lr1e-3",
            "trie",
            depth=4,
            leaf_mode="shared",
            expert_activation="none",
            bound="none",
            g_lr=1e-3,
        ),
        # Linear experts with a single tanh after the mixture: no per-leaf
        # saturation, but the output still matches the bounded coefficients.
        Config(
            "trie-linear-d3-output",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="none",
            bound="output",
        ),
        Config(
            "trie-linear-d3-output-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="none",
            bound="output",
            g_lr=1e-3,
        ),
        Config(
            "trie-linear-d3-relu-output",
            "trie",
            depth=3,
            leaf_mode="linear",
            expert_activation="relu",
            bound="output",
        ),
        Config(
            "trie-shared-d3-output",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="none",
            bound="output",
        ),
        Config(
            "trie-shared-d3-output-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="none",
            bound="output",
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d4-output-lr1e-3",
            "trie",
            depth=4,
            leaf_mode="shared",
            expert_activation="none",
            bound="output",
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d3-relu-output",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="relu",
            bound="output",
        ),
        # Latent-as-path: each depth reads one latent coordinate, so the
        # latent vector is a soft address and the leaves are the modes.
        Config("trie-path-d3", "trie", depth=3, gate_mode="path"),
        Config("trie-path-d4", "trie", depth=4, gate_mode="path"),
        Config("trie-path-d5", "trie", depth=5, gate_mode="path"),
        Config("trie-path-d6", "trie", depth=6, gate_mode="path"),
        Config(
            "trie-path-d5-none",
            "trie",
            depth=5,
            gate_mode="path",
            expert_activation="none",
            bound="none",
            note="unbounded static leaves on a latent path",
        ),
        Config(
            "trie-path-d5-lr1e-3",
            "trie",
            depth=5,
            gate_mode="path",
            g_lr=1e-3,
        ),
        Config(
            "trie-path-d6-lr1e-3",
            "trie",
            depth=6,
            gate_mode="path",
            g_lr=1e-3,
        ),
        Config(
            "trie-path-d7",
            "trie",
            depth=7,
            gate_mode="path",
            note="128 leaves; more modes for the 107-cat app regime",
        ),
        Config(
            "trie-path-d8",
            "trie",
            depth=8,
            gate_mode="path",
            note="256 leaves; uses 8 of 128 latent dims as the address",
        ),
        Config(
            "trie-path-proj-d7",
            "trie",
            depth=7,
            gate_mode="path",
            path_proj=True,
        ),
        Config(
            "trie-path-proj-d8",
            "trie",
            depth=8,
            gate_mode="path",
            path_proj=True,
        ),
        Config(
            "trie-path-d5-b1",
            "trie",
            depth=5,
            gate_mode="path",
            beta=1.0,
            note="softer latent-path gates",
        ),
        Config(
            "trie-path-d5-b4",
            "trie",
            depth=5,
            gate_mode="path",
            beta=4.0,
            note="sharper latent-path gates",
        ),
        Config(
            "trie-path-proj-d5",
            "trie",
            depth=5,
            gate_mode="path",
            path_proj=True,
            note="learned projection from 128-D latent to 5 path logits",
        ),
        Config(
            "trie-path-proj-d5-lr1e-3",
            "trie",
            depth=5,
            gate_mode="path",
            path_proj=True,
            g_lr=1e-3,
        ),
        Config(
            "trie-path-d5-shared",
            "trie",
            depth=5,
            gate_mode="path",
            leaf_mode="shared",
            expert_activation="none",
            bound="none",
        ),
        Config(
            "trie-path-d5-nowarm",
            "trie",
            depth=5,
            gate_mode="path",
            warmup=0,
            note="no Gaussian warm-up; let the leaf mixture find modes",
        ),
        Config(
            "trie-path-d5-nowarm-lr1e-3",
            "trie",
            depth=5,
            gate_mode="path",
            warmup=0,
            g_lr=1e-3,
        ),
        Config(
            "trie-path-d5-noreg",
            "trie",
            depth=5,
            gate_mode="path",
            balance_lambda=0.0,
            note="no balance regularizer",
        ),
        Config(
            "trie-path-d5-nowarm-noreg",
            "trie",
            depth=5,
            gate_mode="path",
            warmup=0,
            balance_lambda=0.0,
        ),
        # Direct leaf-usage regularisation, to stop the tree collapsing onto
        # three or four prototypes.
        Config(
            "trie-static-d5-leafbal",
            "trie",
            depth=5,
            leaf_balance_lambda=1.0,
        ),
        Config(
            "trie-path-d5-leafbal",
            "trie",
            depth=5,
            gate_mode="path",
            leaf_balance_lambda=1.0,
        ),
        Config(
            "trie-path-d5-leafbal-lr1e-3",
            "trie",
            depth=5,
            gate_mode="path",
            leaf_balance_lambda=1.0,
            g_lr=1e-3,
        ),
        Config(
            "trie-shared-d3-leafbal-lr1e-3",
            "trie",
            depth=3,
            leaf_mode="shared",
            expert_activation="none",
            bound="none",
            leaf_balance_lambda=1.0,
            g_lr=1e-3,
        ),
        # A smooth linear path plus the gated prototypes: interpolation for
        # small data, mode structure from the tree.
        Config(
            "trie-path-d5-residual",
            "trie",
            depth=5,
            gate_mode="path",
            residual=True,
            bound="output",
        ),
        Config(
            "trie-path-proj-d5-residual",
            "trie",
            depth=5,
            gate_mode="path",
            path_proj=True,
            residual=True,
            bound="output",
        ),
        Config(
            "trie-static-d5-residual",
            "trie",
            depth=5,
            residual=True,
            bound="output",
        ),
        Config(
            "trie-path-d5-residual-lr1e-3",
            "trie",
            depth=5,
            gate_mode="path",
            residual=True,
            bound="output",
            g_lr=1e-3,
        ),
    ]
    return configs


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_one(
    cfg: Config,
    real: torch.Tensor,
    mapping_t: torch.Tensor,
    real_mean: torch.Tensor,
    real_var: torch.Tensor,
    seed: int,
    device: torch.device,
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    latent = mapping_t.shape[1]
    out_dim = real.shape[1]
    model = cfg.build(latent, out_dim).to(device)
    critic = CoefficientCritic(out_dim, hidden=cfg.critic_hidden).to(device)

    opt_g = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.g_lr,
        betas=(0.5, 0.999),
    )
    opt_d = torch.optim.Adam(
        critic.parameters(), lr=cfg.d_lr, betas=(0.5, 0.999)
    )
    bce = nn.BCEWithLogitsLoss()
    started = time.time()

    def generator_loss(z: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if cfg.kind == "trie":
            fake, p_node, p_route, _ = model(z, return_aux=True)
            balance = model.balance_loss(p_node, p_route)
        else:
            fake = cfg.generator_coefficients(model, z)
            balance = z.new_zeros(())
        fake_logits = critic(fake)
        adv = bce(fake_logits, torch.ones_like(fake_logits))
        moment = F.mse_loss(fake.mean(dim=0), real_mean) + F.mse_loss(
            fake.var(dim=0, unbiased=False), real_var
        )
        loss = adv + cfg.moment_weight * moment + balance
        return loss, {
            "adv": float(adv.detach()),
            "moment": float(moment.detach()),
            "balance": float(balance.detach()),
        }

    warmup_mse = float("nan")
    for step in range(1, cfg.warmup + 1):
        z = torch.randn(cfg.batch, latent, device=device)
        target = torch.tanh(z @ mapping_t.T)
        if cfg.kind == "trie":
            output, p_node, p_route, _ = model(z, return_aux=True)
            balance = model.balance_loss(p_node, p_route)
        else:
            output = cfg.generator_coefficients(model, z)
            balance = z.new_zeros(())
        loss = F.mse_loss(output, target) + balance
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
        warmup_mse = float(F.mse_loss(output, target).detach())
        if verbose and (step % 300 == 0 or step == cfg.warmup):
            print(
                f"  [{cfg.name} seed {seed}] warmup {step}/{cfg.warmup} "
                f"mse {warmup_mse:.5f}",
                flush=True,
            )

    last = {}
    for step in range(1, cfg.steps + 1):
        # Critic update.
        z = torch.randn(cfg.batch, latent, device=device)
        with torch.no_grad():
            fake = cfg.generator_coefficients(model, z)
        real_batch = real[torch.randint(0, len(real), (cfg.batch,), device=device)]
        real_logits = critic(real_batch)
        fake_logits = critic(fake)
        d_loss = bce(
            real_logits, torch.full_like(real_logits, cfg.label_smooth)
        ) + bce(fake_logits, torch.zeros_like(fake_logits))
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        # Generator update.
        z = torch.randn(cfg.batch, latent, device=device)
        g_loss, parts = generator_loss(z)
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()
        last = {
            "d_loss": float(d_loss.detach()),
            "g_loss": float(g_loss.detach()),
            **parts,
        }
        if verbose and (step % 500 == 0 or step == cfg.steps):
            print(
                f"  [{cfg.name} seed {seed}] step {step}/{cfg.steps} "
                f"d {last['d_loss']:.3f} g {last['g_loss']:.3f} "
                f"moment {last['moment']:.4f} balance {last['balance']:.4f}",
                flush=True,
            )

    info = {
        "warmup_mse": warmup_mse,
        "final": last,
        "seconds": round(time.time() - started, 2),
        "trainable_params": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "total_params": int(sum(p.numel() for p in model.parameters())),
    }
    model.eval()
    return model, info


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (
        (a * a).sum(1)[:, None]
        + (b * b).sum(1)[None, :]
        - 2.0 * a @ b.T
    ).clip(min=0.0)


def select_subset(coeff: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Farthest-point subset, so small-data runs are not unlucky clumps."""
    n = len(coeff)
    count = min(count, n)
    if count >= n:
        return np.arange(n)
    scale = coeff.std(axis=0) + 1e-6
    points = coeff / scale
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    chosen = [first]
    distances = pairwise_sq_dists(points, points[first : first + 1])[:, 0]
    while len(chosen) < count:
        nxt = int(np.argmax(distances))
        chosen.append(nxt)
        distances = np.minimum(
            distances, pairwise_sq_dists(points, points[nxt : nxt + 1])[:, 0]
        )
    return np.array(sorted(chosen), dtype=np.int64)


def coeff_metrics(gen: np.ndarray, real: np.ndarray) -> dict:
    """Distribution / coverage metrics for one coefficient block."""
    d_gr = np.sqrt(pairwise_sq_dists(gen, real))
    d_gg = np.sqrt(pairwise_sq_dists(gen, gen))
    d_rr = np.sqrt(pairwise_sq_dists(real, real))
    energy = math.sqrt(
        max(0.0, 2.0 * d_gr.mean() - d_gg.mean() - d_rr.mean())
    )

    scale = real.std(axis=0) + 1e-6
    gs, rs = gen / scale, real / scale
    d_gr_s = np.sqrt(pairwise_sq_dists(gs, rs))
    d_gg_s = np.sqrt(pairwise_sq_dists(gs, gs))
    d_rr_s = np.sqrt(pairwise_sq_dists(rs, rs))
    energy_s = math.sqrt(
        max(0.0, 2.0 * d_gr_s.mean() - d_gg_s.mean() - d_rr_s.mean())
    )

    cov_g = np.cov(gen, rowvar=False)
    cov_r = np.cov(real, rowvar=False)
    cov_rel = float(
        np.linalg.norm(cov_g - cov_r) / (np.linalg.norm(cov_r) + 1e-12)
    )

    return {
        "mean_abs_err": float(np.abs(gen.mean(0) - real.mean(0)).mean()),
        "mean_abs_err_std": float(
            np.abs((gen.mean(0) - real.mean(0)) / scale).mean()
        ),
        "cov_rel_err": cov_rel,
        "energy": float(energy),
        "energy_std": float(energy_s),
        # For each real cat, distance to the nearest generated sample.
        "coverage": float(d_gr.min(axis=0).mean()),
        "coverage_std": float(d_gr_s.min(axis=0).mean()),
        # For each generated sample, distance to the nearest real cat.
        "precision": float(d_gr.min(axis=1).mean()),
        "precision_std": float(d_gr_s.min(axis=1).mean()),
        "diversity": float(d_gg[np.triu_indices(len(gen), k=1)].mean()),
        "real_diversity": float(d_rr[np.triu_indices(len(real), k=1)].mean()),
        "diversity_ratio": float(
            d_gg[np.triu_indices(len(gen), k=1)].mean()
            / (d_rr[np.triu_indices(len(real), k=1)].mean() + 1e-12)
        ),
    }


def occupancy_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (N, V) bool/float, b: (M, V) bool/float -> (N, M) IoU."""
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return inter / union.clamp_min(1.0)


def sdf_metrics(
    gen_coeff: torch.Tensor,
    sdf_basis: np.ndarray,
    sdf_mean: np.ndarray,
    real_sdf: np.ndarray,
    rank_sdf: int,
    train_idx: np.ndarray,
    heldout_idx: np.ndarray,
    max_samples: int = 64,
) -> dict:
    """Decode generated coefficients and compare to all/train/held-out cats."""
    n = min(max_samples, gen_coeff.shape[0])
    basis = torch.from_numpy(sdf_basis.astype(np.float32)).to(gen_coeff.device)
    mean = torch.from_numpy(sdf_mean.astype(np.float32)).to(gen_coeff.device)
    real = torch.from_numpy(real_sdf.astype(np.float32)).to(gen_coeff.device)
    real = real.reshape(len(real), -1)
    real_occ = (real < 0).float()

    gen_sdf = gen_coeff[:n, :rank_sdf] @ basis + mean
    gen_occ = (gen_sdf < 0).float()
    iou = occupancy_iou(gen_occ, real_occ)  # (n, 30)
    sq = (
        (gen_sdf * gen_sdf).sum(1)[:, None]
        + (real * real).sum(1)[None, :]
        - 2.0 * gen_sdf @ real.T
    ).clamp_min(0.0)
    mse = sq / real.shape[1]

    train_t = torch.as_tensor(train_idx, device=gen_coeff.device, dtype=torch.long)
    heldout_t = torch.as_tensor(heldout_idx, device=gen_coeff.device, dtype=torch.long)

    def subset_best_iou(indices: torch.Tensor) -> torch.Tensor | None:
        if len(indices) == 0:
            return None
        return iou[:, indices].max(dim=1).values

    def subset_best_mse(indices: torch.Tensor) -> torch.Tensor | None:
        if len(indices) == 0:
            return None
        return mse[:, indices].min(dim=1).values

    best_all = iou.max(dim=1).values
    best_train = subset_best_iou(train_t)
    best_heldout = subset_best_iou(heldout_t)
    mse_all = mse.min(dim=1).values
    mse_train = subset_best_mse(train_t)
    mse_heldout = subset_best_mse(heldout_t)

    # For each real cat, the best generated match.
    real_best = iou.max(dim=0).values
    train_cover = real_best[train_t].mean() if len(train_t) else None
    heldout_cover = real_best[heldout_t].mean() if len(heldout_t) else None

    def mean_or_nan(value):
        return float("nan") if value is None else float(value.mean())

    return {
        "n_samples": int(n),
        "best_iou_all_mean": float(best_all.mean()),
        "best_iou_all_min": float(best_all.min()),
        "best_iou_train_mean": mean_or_nan(best_train),
        "best_iou_heldout_mean": mean_or_nan(best_heldout),
        "best_sdf_mse_all_mean": float(mse_all.mean()),
        "best_sdf_mse_train_mean": mean_or_nan(mse_train),
        "best_sdf_mse_heldout_mean": mean_or_nan(mse_heldout),
        "train_coverage_iou": mean_or_nan(train_cover),
        "heldout_coverage_iou": mean_or_nan(heldout_cover),
        "inside_fraction_mean": float(gen_occ.mean(dim=1).mean()),
        "inside_fraction_std": float(gen_occ.mean(dim=1).std()),
    }


def pca_recon_metrics(
    real_coeff: torch.Tensor,
    sdf_basis: np.ndarray,
    sdf_mean: np.ndarray,
    real_sdf: np.ndarray,
    rank_sdf: int,
) -> dict:
    """The ceiling for any generator that only outputs PCA coefficients."""
    basis = torch.from_numpy(sdf_basis.astype(np.float32)).to(real_coeff.device)
    mean = torch.from_numpy(sdf_mean.astype(np.float32)).to(real_coeff.device)
    real = torch.from_numpy(real_sdf.astype(np.float32)).to(real_coeff.device)
    real = real.reshape(len(real), -1)
    real_occ = (real < 0).float()
    recon = real_coeff[:, :rank_sdf] @ basis + mean
    recon_iou = occupancy_iou((recon < 0).float(), real_occ)
    recon_mse = ((recon - real) ** 2).mean(dim=1)
    return {
        "iou_mean": float(recon_iou.max(dim=1).values.mean()),
        "iou_min": float(recon_iou.max(dim=1).values.min()),
        "mse_mean": float(recon_mse.mean()),
        "mse_max": float(recon_mse.max()),
    }


@torch.no_grad()
def evaluate_model(
    cfg: Config,
    model: nn.Module,
    all_real: torch.Tensor,
    train_real: torch.Tensor,
    heldout_real: torch.Tensor,
    sdf_basis: np.ndarray,
    sdf_mean: np.ndarray,
    real_sdf: np.ndarray,
    rank_sdf: int,
    train_idx: np.ndarray,
    heldout_idx: np.ndarray,
    n_samples: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed + 10_000)
    latent = getattr(model, "latent", 128)
    z = torch.randn(n_samples, latent, device=device)
    gen = cfg.generator_coefficients(model, z)
    gen_np = gen.detach().cpu().numpy().astype(np.float64)
    all_np = all_real.detach().cpu().numpy().astype(np.float64)
    train_np = train_real.detach().cpu().numpy().astype(np.float64)
    heldout_np = heldout_real.detach().cpu().numpy().astype(np.float64)

    metrics = {
        "all": coeff_metrics(gen_np, all_np),
        "train": coeff_metrics(gen_np, train_np),
        "sdf_coeff": coeff_metrics(
            gen_np[:, :rank_sdf], all_np[:, :rank_sdf]
        ),
        "colour_coeff": coeff_metrics(
            gen_np[:, rank_sdf:], all_np[:, rank_sdf:]
        ),
        "sdf_volume": sdf_metrics(
            gen, sdf_basis, sdf_mean, real_sdf, rank_sdf,
            train_idx, heldout_idx,
        ),
    }
    if len(heldout_np):
        metrics["heldout"] = coeff_metrics(gen_np, heldout_np)

    if cfg.kind == "trie":
        metrics["leaf_usage"] = model.leaf_usage(z)
        # Hard routing gives a discrete sample; report its coverage too.
        hard = model(z, hard=True)
        hard_np = hard.detach().cpu().numpy().astype(np.float64)
        metrics["hard_all"] = coeff_metrics(hard_np, all_np)
        metrics["hard_train"] = coeff_metrics(hard_np, train_np)
        if len(heldout_np):
            metrics["hard_heldout"] = coeff_metrics(hard_np, heldout_np)
        metrics["hard_sdf_volume"] = sdf_metrics(
            hard, sdf_basis, sdf_mean, real_sdf, rank_sdf,
            train_idx, heldout_idx,
        )
    return metrics


# ---------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------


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


def projection_cell(sdf: np.ndarray, pad: int = 1) -> np.ndarray:
    inside = (sdf < 0).astype(np.uint8)
    views = [
        inside.max(axis=0),
        inside.max(axis=1),
        inside.max(axis=2),
    ]
    return np.concatenate([np.pad(v, pad) for v in views], axis=1)


def contact_sheet_grid(
    path: Path,
    sdfs: np.ndarray,
    columns: int = 8,
    scale: int = 2,
) -> None:
    """A plain grid, for showing every leaf prototype."""
    cells = [projection_cell(sdf) for sdf in sdfs]
    if not cells:
        return
    cell_h, cell_w = cells[0].shape
    rows = (len(cells) + columns - 1) // columns
    gap = 3
    sheet = np.full(
        (
            rows * (cell_h * scale + gap) + gap,
            columns * (cell_w * scale + gap) + gap,
        ),
        25,
        dtype=np.uint8,
    )
    for index, cell in enumerate(cells):
        row, column = divmod(index, columns)
        y = gap + row * (cell_h * scale + gap)
        x = gap + column * (cell_w * scale + gap)
        enlarged = np.kron(cell, np.ones((scale, scale), dtype=np.uint8)) * 225
        sheet[y : y + enlarged.shape[0], x : x + enlarged.shape[1]] = enlarged
    write_png(path, np.repeat(sheet[:, :, None], 3, axis=2))


def contact_sheet(
    path: Path,
    rows: list[tuple[str, np.ndarray]],
    columns: int = 8,
    scale: int = 2,
) -> None:
    """rows is a list of (label, (N, 64, 64, 64) SDF) and writes one image."""
    row_cells: list[list[np.ndarray | None]] = []
    for _, sdfs in rows:
        count = min(columns, len(sdfs))
        cells = [projection_cell(sdfs[i]) for i in range(count)]
        row_cells.append(cells + [None] * (columns - count))
    if not any(cell is not None for row in row_cells for cell in row):
        return
    cell_h, cell_w = next(
        cell.shape for row in row_cells for cell in row if cell is not None
    )
    for row in row_cells:
        for i, cell in enumerate(row):
            if cell is None:
                row[i] = np.zeros((cell_h, cell_w), dtype=np.uint8)
    cells = [cell for row in row_cells for cell in row]
    n_rows = len(rows)
    gap = 3
    sheet = np.full(
        (
            n_rows * (cell_h * scale + gap) + gap,
            columns * (cell_w * scale + gap) + gap,
        ),
        25,
        dtype=np.uint8,
    )
    for index, cell in enumerate(cells):
        row, column = divmod(index, columns)
        y = gap + row * (cell_h * scale + gap)
        x = gap + column * (cell_w * scale + gap)
        enlarged = np.kron(cell, np.ones((scale, scale), dtype=np.uint8)) * 225
        sheet[y : y + enlarged.shape[0], x : x + enlarged.shape[1]] = enlarged
    rgb = np.repeat(sheet[:, :, None], 3, axis=2)
    write_png(path, rgb)


def decode_sdf(
    coeff: torch.Tensor,
    sdf_basis: np.ndarray,
    sdf_mean: np.ndarray,
    rank_sdf: int,
) -> np.ndarray:
    basis = torch.from_numpy(sdf_basis.astype(np.float32)).to(coeff.device)
    mean = torch.from_numpy(sdf_mean.astype(np.float32)).to(coeff.device)
    sdf = coeff[:, :rank_sdf] @ basis + mean
    return sdf.detach().cpu().numpy().reshape(-1, 64, 64, 64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "cats64.npz")
    parser.add_argument("--out", type=Path, default=root / ".scratch" / "soft_trie_exp")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--train-counts",
        type=int,
        nargs="+",
        default=[30, 16, 8, 4],
        help="how many real cats the GAN sees; the rest are held out",
    )
    parser.add_argument("--configs", type=str, nargs="*", default=None,
                        help="names to run; default is the built-in sweep")
    parser.add_argument("--warmup", type=int, default=None,
                        help="override warm-up steps for every config")
    parser.add_argument("--steps", type=int, default=None,
                        help="override adversarial steps for every config")
    parser.add_argument("--rank-sdf", type=int, default=24,
                        help="SDF PCA rank (match the dataset's basis)")
    parser.add_argument("--rank-colour", type=int, default=10,
                        help="colour PCA rank (match the dataset's basis)")
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--max-decode", type=int, default=64)
    parser.add_argument("--quick", action="store_true",
                        help="tiny run for smoke-testing the script")
    parser.add_argument("--no-samples", action="store_true",
                        help="skip contact sheets")
    parser.add_argument("--resume", action="store_true",
                        help="keep runs already in <out>/results.json and "
                             "continue with the missing (count, config, seed) "
                             "combinations")
    parser.add_argument("--save-models", action="store_true",
                        help="save each final generator state_dict next to "
                             "the results, for exporting a winner")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def real_subset_sdf_reference(
    real_sdf: np.ndarray,
    train_idx: np.ndarray,
    heldout_idx: np.ndarray,
    device: torch.device,
) -> dict:
    """What the training cats alone can cover, without a generator."""
    real = torch.from_numpy(real_sdf.astype(np.float32)).to(device)
    real = real.reshape(len(real), -1)
    occ = (real < 0).float()
    train_t = torch.as_tensor(train_idx, device=device, dtype=torch.long)
    heldout_t = torch.as_tensor(heldout_idx, device=device, dtype=torch.long)
    train_occ = occ[train_t]
    iou = occupancy_iou(train_occ, occ)
    best_all = iou.max(dim=1).values
    best_train = iou[:, train_t].max(dim=1).values
    best_heldout = (
        iou[:, heldout_t].max(dim=1).values if len(heldout_t) else None
    )
    real_best = iou.max(dim=0).values
    train_cover = real_best[train_t].mean()
    heldout_cover = (
        real_best[heldout_t].mean() if len(heldout_t) else None
    )
    return {
        "best_iou_all_mean": float(best_all.mean()),
        "best_iou_train_mean": float(best_train.mean()),
        "best_iou_heldout_mean": float("nan")
        if best_heldout is None
        else float(best_heldout.mean()),
        "train_coverage_iou": float(train_cover),
        "heldout_coverage_iou": float("nan")
        if heldout_cover is None
        else float(heldout_cover),
    }


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)

    (
        sdf_mean,
        sdf_basis,
        sdf_coeff,
        colour_mean,
        colour_basis,
        colour_coeff,
    ) = load_coefficients(args.data, args.rank_sdf, args.rank_colour)
    rank_sdf = sdf_basis.shape[0]
    rank_colour = colour_basis.shape[0]
    all_real_np = np.concatenate([sdf_coeff, colour_coeff], axis=1)
    all_real = torch.from_numpy(all_real_np).to(device)
    out_dim = all_real.shape[1]
    latent = 128
    print(
        f"{len(all_real)} cats, coefficients {all_real.shape}, "
        f"ranks {rank_sdf}/{rank_colour}",
        flush=True,
    )

    archive = np.load(args.data)
    real_sdf = archive["sdf"].astype(np.float32)
    real_sdf = real_sdf.reshape(len(real_sdf), 64, 64, 64)

    configs = default_configs()
    if args.configs:
        wanted = set(args.configs)
        configs = [c for c in configs if c.name in wanted]
        missing = wanted - {c.name for c in configs}
        if missing:
            raise SystemExit(f"unknown configs: {sorted(missing)}")
    if args.quick:
        configs = [c for c in configs if c.name in {
            "mlp-h128", "trie-static-d3", "trie-static-d5", "trie-linear-d3"
        }]
        args.seeds = args.seeds[:1]
        args.train_counts = [30, 8]
        args.warmup = args.warmup or 30
        args.steps = args.steps or 40
        args.n_samples = min(args.n_samples, 24)
        args.max_decode = min(args.max_decode, 8)

    for cfg in configs:
        cfg.rank_sdf = args.rank_sdf
        cfg.rank_colour = args.rank_colour
        if args.warmup is not None:
            cfg.warmup = args.warmup
        if args.steps is not None:
            cfg.steps = args.steps

    results = {
        "data": str(args.data),
        "device": str(device),
        "train_counts": args.train_counts,
        "seeds": args.seeds,
        "real_coefficients": all_real_np.tolist(),
        "real_mean": all_real.mean(0).detach().cpu().tolist(),
        "real_var": all_real.var(0, unbiased=False).detach().cpu().tolist(),
        "rank_sdf": int(rank_sdf),
        "rank_colour": int(rank_colour),
        "runs": [],
        "subset_reference": [],
    }

    completed: set[tuple[int, str, int]] = set()
    subset_done: set[tuple[int, int]] = set()
    if args.resume:
        resume_path = args.out / "results.json"
        if resume_path.exists():
            previous = json.loads(resume_path.read_text())
            results["runs"] = previous.get("runs", [])
            results["subset_reference"] = previous.get(
                "subset_reference", []
            )
            for run in results["runs"]:
                completed.add(
                    (
                        int(run["train_count"]),
                        str(run["config"]["name"]),
                        int(run["seed"]),
                    )
                )
            for reference in results["subset_reference"]:
                subset_done.add(
                    (int(reference["count"]), int(reference["seed"]))
                )
            print(
                f"resume: {len(completed)} runs and "
                f"{len(subset_done)} subset references already present",
                flush=True,
            )
        else:
            print(f"resume: no {resume_path}, starting fresh", flush=True)

    # Reference: the real cats themselves, and the PCA reconstruction ceiling.
    results["real_reference"] = {
        "all": coeff_metrics(all_real_np, all_real_np),
        "pca": pca_recon_metrics(
            all_real, sdf_basis, sdf_mean, real_sdf, rank_sdf
        ),
    }

    for count in args.train_counts:
        count = min(count, len(all_real_np))
        count_rows: list[tuple[str, np.ndarray]] = []
        for seed in args.seeds:
            train_idx = select_subset(all_real_np, count, seed)
            heldout_idx = np.setdiff1d(
                np.arange(len(all_real_np)), train_idx
            ).astype(np.int64)
            train_np = all_real_np[train_idx]
            train_real = all_real[train_idx]
            heldout_real = all_real[heldout_idx]

            mapping = gaussian_mapping(train_np, latent, seed)
            mapping_t = torch.from_numpy(mapping.astype(np.float32)).to(device)
            real_mean = train_real.mean(0)
            real_var = train_real.var(0, unbiased=False)

            subset_ref = {
                "count": int(count),
                "seed": int(seed),
                "train_indices": train_idx.tolist(),
                "heldout_indices": heldout_idx.tolist(),
                "coeff_all": coeff_metrics(train_np, all_real_np),
                "coeff_train": coeff_metrics(train_np, train_np),
                "sdf": real_subset_sdf_reference(
                    real_sdf, train_idx, heldout_idx, device
                ),
            }
            if len(heldout_idx):
                subset_ref["coeff_heldout"] = coeff_metrics(
                    train_np, all_real_np[heldout_idx]
                )
            if (int(count), int(seed)) not in subset_done:
                results["subset_reference"].append(subset_ref)

            if not args.no_samples and seed == args.seeds[0]:
                count_rows.append(("real-train", real_sdf[train_idx]))
                if len(heldout_idx):
                    count_rows.append(("real-heldout", real_sdf[heldout_idx]))

            for cfg in configs:
                if (int(count), cfg.name, int(seed)) in completed:
                    continue
                print(
                    f"\n=== {cfg.name} count {count} seed {seed} ===",
                    flush=True,
                )
                model, info = train_one(
                    cfg, train_real, mapping_t, real_mean, real_var, seed,
                    device, verbose=True,
                )
                metrics = evaluate_model(
                    cfg, model, all_real, train_real, heldout_real,
                    sdf_basis, sdf_mean, real_sdf, rank_sdf,
                    train_idx, heldout_idx, args.n_samples, seed, device,
                )
                run = {
                    "train_count": int(count),
                    "train_indices": train_idx.tolist(),
                    "heldout_indices": heldout_idx.tolist(),
                    "config": asdict(cfg),
                    "seed": seed,
                    "train": info,
                    "metrics": metrics,
                }
                results["runs"].append(run)
                if args.save_models:
                    torch.save(
                        {
                            "config": asdict(cfg),
                            "state_dict": model.state_dict(),
                            "latent": int(latent),
                            "train_count": int(count),
                            "seed": int(seed),
                        },
                        args.out
                        / f"model_count{count}_{cfg.name}_seed{seed}.pt",
                    )
                heldout_cover = metrics.get("heldout", {}).get(
                    "coverage", float("nan")
                )
                heldout_iou = metrics["sdf_volume"][
                    "best_iou_heldout_mean"
                ]
                print(
                    f"  -> all energy {metrics['all']['energy']:.3f} "
                    f"train cover {metrics['train']['coverage']:.3f} "
                    f"heldout cover {heldout_cover:.3f} | "
                    f"SDF IoU all {metrics['sdf_volume']['best_iou_all_mean']:.3f} "
                    f"heldout {heldout_iou:.3f}",
                    flush=True,
                )

                if not args.no_samples:
                    torch.manual_seed(seed + 20_000)
                    z = torch.randn(8, latent, device=device)
                    coeff = cfg.generator_coefficients(model, z)
                    sdfs = decode_sdf(coeff, sdf_basis, sdf_mean, rank_sdf)
                    if seed == args.seeds[0]:
                        count_rows.append((f"{cfg.name}", sdfs))
                        rows = [("real-train", real_sdf[train_idx])]
                        if len(heldout_idx):
                            rows.append(
                                ("real-heldout", real_sdf[heldout_idx])
                            )
                        rows.append((cfg.name, sdfs))
                        contact_sheet(
                            args.out / f"count{count}_{cfg.name}.png", rows
                        )
                        if cfg.kind == "trie":
                            prototypes = model.leaf_prototypes()
                            if prototypes is not None:
                                proto_sdf = decode_sdf(
                                    prototypes, sdf_basis, sdf_mean, rank_sdf
                                )
                                contact_sheet_grid(
                                    args.out
                                    / f"count{count}_{cfg.name}_leaves.png",
                                    proto_sdf,
                                    columns=min(8, len(proto_sdf)),
                                )

                # Save incrementally so a long Colab run is not lost.
                with open(args.out / "results.json", "w") as handle:
                    json.dump(results, handle, indent=2)

        if not args.no_samples:
            contact_sheet(
                args.out / f"count{count}_all.png", count_rows
            )

    # Summary tables, averaged over seeds, one block per training-set size.
    groups: dict[tuple[int, str], list[dict]] = {}
    for run in results["runs"]:
        key = (run["train_count"], run["config"]["name"])
        groups.setdefault(key, []).append(run)

    def group_mean(runs: list[dict], path: list[str]) -> float:
        values = []
        for run in runs:
            value = run["metrics"]
            for key in path:
                value = value.get(key, {})
            if isinstance(value, (int, float)):
                values.append(float(value))
        return float(np.mean(values)) if values else float("nan")

    print("\n=== summary (mean over seeds) ===", flush=True)
    for count in args.train_counts:
        print(f"\n-- train cats: {count} --", flush=True)
        print(
            f"{'config':28s} {'energy':>7s} {'tcover':>7s} {'tprec':>7s} "
            f"{'hcover':>7s} {'hprec':>7s} {'hIoU':>6s} {'hCIoU':>6s} "
            f"{'hardIoU':>7s} {'hardCIoU':>8s} {'div':>6s} {'params':>7s}"
        )
        for (group_count, name), runs in groups.items():
            if group_count != count:
                continue
            print(
                f"{name:28s} "
                f"{group_mean(runs, ['all', 'energy']):7.3f} "
                f"{group_mean(runs, ['train', 'coverage']):7.3f} "
                f"{group_mean(runs, ['train', 'precision']):7.3f} "
                f"{group_mean(runs, ['heldout', 'coverage']):7.3f} "
                f"{group_mean(runs, ['heldout', 'precision']):7.3f} "
                f"{group_mean(runs, ['sdf_volume', 'best_iou_heldout_mean']):6.3f} "
                f"{group_mean(runs, ['sdf_volume', 'heldout_coverage_iou']):6.3f} "
                f"{group_mean(runs, ['hard_sdf_volume', 'best_iou_heldout_mean']):7.3f} "
                f"{group_mean(runs, ['hard_sdf_volume', 'heldout_coverage_iou']):8.3f} "
                f"{group_mean(runs, ['all', 'diversity_ratio']):6.2f} "
                f"{runs[0]['train']['trainable_params']:7d}",
                flush=True,
            )

    results["summary"] = {
        f"{count}:{name}": {
            "count": count,
            "config": name,
            "n": len(runs),
            "all_energy": group_mean(runs, ["all", "energy"]),
            "train_coverage": group_mean(runs, ["train", "coverage"]),
            "train_precision": group_mean(runs, ["train", "precision"]),
            "heldout_coverage": group_mean(runs, ["heldout", "coverage"]),
            "heldout_precision": group_mean(runs, ["heldout", "precision"]),
            "sdf_iou_all": group_mean(
                runs, ["sdf_volume", "best_iou_all_mean"]
            ),
            "sdf_iou_train": group_mean(
                runs, ["sdf_volume", "best_iou_train_mean"]
            ),
            "sdf_iou_heldout": group_mean(
                runs, ["sdf_volume", "best_iou_heldout_mean"]
            ),
            "sdf_heldout_coverage_iou": group_mean(
                runs, ["sdf_volume", "heldout_coverage_iou"]
            ),
            "sdf_train_coverage_iou": group_mean(
                runs, ["sdf_volume", "train_coverage_iou"]
            ),
            "hard_sdf_iou_heldout": group_mean(
                runs, ["hard_sdf_volume", "best_iou_heldout_mean"]
            ),
            "hard_sdf_heldout_coverage_iou": group_mean(
                runs, ["hard_sdf_volume", "heldout_coverage_iou"]
            ),
            "diversity_ratio": group_mean(
                runs, ["all", "diversity_ratio"]
            ),
            "trainable_params": runs[0]["train"]["trainable_params"],
        }
        for (count, name), runs in groups.items()
    }
    with open(args.out / "results.json", "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {args.out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
