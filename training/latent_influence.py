"""Rank latent dimensions by how much they move the decoded SDF shape.

The influence of a latent axis is the mean norm of the shape-space Jacobian,
weighted by the frozen PCA basis metric: ``|| d(sdf)/d(z_d) ||``.  Exporters
write the top indices into the manifest and the app shows those sliders first.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch


def _basis_metric(basis: np.ndarray) -> torch.Tensor:
    matrix = torch.from_numpy(np.asarray(basis, np.float32))
    return matrix @ matrix.T


def _rank(squared: torch.Tensor) -> np.ndarray:
    values = torch.sqrt(squared.clamp_min(0)).mean(dim=0)
    return values.detach().cpu().numpy()


def coefficient_influence(
    coefficients: Callable[[torch.Tensor], torch.Tensor],
    basis: np.ndarray,
    latent: int,
    count: int = 64,
    seed: int = 7,
) -> np.ndarray:
    """Influence for any differentiable latent -> SDF-coefficient map."""

    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(count, latent, generator=generator).requires_grad_(True)
    output = coefficients(z)
    metric = _basis_metric(basis)
    rows = []
    for index in range(output.shape[1]):
        (grad,) = torch.autograd.grad(
            output[:, index].sum(), z, retain_graph=True
        )
        rows.append(grad)
    jacobian = torch.stack(rows, dim=1)
    squared = torch.einsum("nar,ab,nbr->n", jacobian, metric, jacobian)
    return _rank(squared)


def mlp_influence(
    model,
    basis: np.ndarray,
    count: int = 64,
    seed: int = 7,
) -> np.ndarray:
    def coefficients(z: torch.Tensor) -> torch.Tensor:
        sdf_coefficients, _colour = model.coefficients(z)
        return sdf_coefficients

    return coefficient_influence(
        coefficients, basis, model.latent, count=count, seed=seed
    )


def mixture_influence(
    prototypes: np.ndarray,
    basis: np.ndarray,
    temperature: float,
    count: int = 64,
    seed: int = 7,
) -> np.ndarray:
    prototype_tensor = torch.from_numpy(
        np.asarray(prototypes, np.float32)
    )
    metric = _basis_metric(basis)
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(count, len(prototype_tensor), generator=generator)
    weights = torch.softmax(temperature * z, dim=1)
    # d coef / d z = T * (diag(w) - w w^T) P for each sample.
    jacobian = temperature * (
        weights[:, :, None] * prototype_tensor[None, :, :]
        - weights[:, :, None]
        * (weights @ prototype_tensor)[:, None, :]
    )
    squared = torch.einsum("nla,ab,nlb->nl", jacobian, metric, jacobian)
    return _rank(squared)


def top_indices(values: np.ndarray, count: int) -> list[int]:
    order = np.argsort(values)[::-1]
    return [int(index) for index in order[:count]]
