# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import Literal

import einops
import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)


CRPSBackend = Literal["naive", "stable"]


class CRPS(BaseLoss):
    """Kernel CRPS loss for ensemble predictions."""

    def __init__(
        self,
        alpha: float = 0.95,
        backend: CRPSBackend = "stable",
        no_autocast: bool = True,
        ignore_nans: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Latitude- and (inverse-)variance-weighted kernel CRPS loss.

        ``alpha`` controls the interpolation between standard CRPS and fair CRPS. ``alpha=0`` gives standard
        CRPS, ``alpha=1`` gives fair CRPS, and values between 0 and 1 give the almost fair CRPS formulation.

        Parameters
        ----------
        alpha : float
            Factor for linear combination of fair (unbiased, ensemble variance component weighted by (ens-size-1)^-1)
            and standard CRPS (1.0 = fully fair, 0.0 = fully unfair)
        backend : {"naive", "stable"}
            Backend used for the point-wise CRPS calculation. The naive backend uses a simple loop over unordered
            ensemble-member pairs and avoids materializing the full pairwise tensor. The stable backend materializes
            pairwise tensors and uses the numerically stable all-pairs formulation.
        no_autocast : bool, optional
            Deactivate autocast for the kernel CRPS calculation
        ignore_nans : bool, optional
            Allow nans in the loss and apply methods ignoring nans for measuring the loss, by default False
        """
        super().__init__(ignore_nans=ignore_nans)

        self._validate_arguments(alpha, backend)

        self.alpha = alpha
        self.backend = backend
        self.no_autocast = no_autocast

    @staticmethod
    def _validate_arguments(alpha: float, backend: CRPSBackend) -> None:
        """Validate CRPS constructor arguments."""
        if not 0.0 <= alpha <= 1.0:
            msg = f"alpha must be in the range [0, 1], got {alpha}"
            raise ValueError(msg)
        if backend not in ("naive", "stable"):
            msg = f"Unknown CRPS backend {backend!r}. Expected one of: 'naive', 'stable'."
            raise ValueError(msg)

    def mask_nans(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask CRPS inputs while preserving each tensor's ensemble size."""
        target_nan_mask = torch.isnan(target).any(dim=TensorDim.ENSEMBLE_DIM, keepdim=True)
        pred_nan_mask = torch.isnan(pred).any(dim=TensorDim.ENSEMBLE_DIM, keepdim=True)
        nan_mask = target_nan_mask | pred_nan_mask
        target = target.masked_fill(nan_mask, 0.0)
        pred = pred.masked_fill(nan_mask, 0.0)
        return pred, target

    def _kernel_crps(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        alpha: float | None = None,
        backend: CRPSBackend | None = None,
    ) -> torch.Tensor:
        """Kernel (ensemble) CRPS.

        Parameters
        ----------
        preds : torch.Tensor
            Predicted ensemble, shape (batch_size, n_out_steps, n_vars, latlon, ens_size).
        targets : torch.Tensor
            Ground truth, shape (batch_size, n_out_steps, n_vars, latlon, 1).
        alpha : float
            Factor for linear combination of fair (unbiased, ensemble variance component weighted by (ens-size-1)^-1)
            and standard CRPS (1.0 = fully fair, 0.0 = fully unfair).
        backend : {"naive", "stable"}
            Backend used for the point-wise CRPS calculation.

        Returns
        -------
        CRPS : torch.Tensor
            The point-wise kernel CRPS, shape (batch_size, n_out_steps, n_vars, latlon).
        """
        # Remove ensemble dim for ground truth.
        targets = targets.squeeze(-1)
        alpha = self.alpha if alpha is None else alpha
        backend = self.backend if backend is None else backend
        ens_size = preds.shape[-1]
        assert ens_size > 1, "Ensemble size must be greater than 1."

        if backend == "naive":
            return self._kernel_crps_chunked(preds, targets, alpha)
        if backend == "stable":
            return self._kernel_crps_stable(preds, targets, alpha)

        msg = f"Unknown CRPS backend {backend!r}. Expected one of: 'naive', 'stable'."
        raise ValueError(msg)
    
    def _kernel_crps_chunked(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        alpha: float,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        """Memory-efficient CRPS using spatial chunking for very large latlon dimensions.
        
        Parameters
        ----------
        preds : torch.Tensor
            Predicted ensemble, shape (batch_size, n_out_steps, n_vars, latlon, ens_size).
        targets : torch.Tensor
            Ground truth, shape (batch_size, n_out_steps, n_vars, latlon).
        alpha : float
            CRPS alpha parameter.
        chunk_size : int
            Number of spatial points to process per chunk.
            
        Returns
        -------
        torch.Tensor
            CRPS values with shape (batch_size, n_out_steps, n_vars, latlon).
        """
        latlon_dim = preds.shape[-2]
        result = []
        
        for start_idx in range(0, latlon_dim, chunk_size):
            end_idx = min(start_idx + chunk_size, latlon_dim)
            preds_chunk = preds[..., start_idx:end_idx, :]
            targets_chunk = targets[..., start_idx:end_idx]
            
            crps_chunk = self._kernel_crps_naive(preds_chunk, targets_chunk, alpha)
            result.append(crps_chunk)
            torch.cuda.empty_cache()
        
        return torch.cat(result, dim=-1)

    @staticmethod
    def _kernel_crps_naive(preds: torch.Tensor, targets: torch.Tensor, alpha: float) -> torch.Tensor:
        """CRPS formulation using a simple loop over unordered ensemble-member pairs."""
        ens_size = preds.shape[-1]
        torch.cuda.empty_cache()

        # Compute MAE more efficiently - avoid expanding targets unnecessarily
        # Reshape for efficient computation
        original_shape = preds.shape
        preds_flat = preds.reshape(-1, ens_size)
        targets_flat = targets.reshape(-1, 1)
        
        mae_flat = torch.mean(torch.abs(targets_flat - preds_flat), dim=-1)
        mae = mae_flat.reshape(original_shape[:-1])
        
        coef = -(alpha / (ens_size * (ens_size - 1)) + (1.0 - alpha) / (ens_size**2))

        ens_var = torch.zeros_like(mae)
        # Accumulate pairwise differences in chunks to save memory
        for i in range(ens_size - 1):
            pred_i = preds[..., i]
            for j in range(i + 1, ens_size):
                pred_j = preds[..., j]
                ens_var += torch.abs(pred_i - pred_j)
                del pred_j
        
        # Normalize by pair count
        ens_var = ens_var / (ens_size * (ens_size - 1) / 2)
        torch.cuda.empty_cache()

        return mae + coef * ens_var

    @staticmethod
    def _kernel_crps_stable(preds: torch.Tensor, targets: torch.Tensor, alpha: float) -> torch.Tensor:
        """CRPS formulation using numerically stable computation without materializing full pairwise tensors."""
        ens_size = preds.shape[-1]

        epsilon = (1.0 - alpha) / ens_size
        coef = 1.0 / (2.0 * ens_size * (ens_size - 1))
        
        # Compute error term: |ensemble - target|
        # Shape: (batch, t, var, latlon, ens_size)
        abs_errors = torch.abs(preds - targets.unsqueeze(dim=-1))
        
        # Accumulate result without materializing full pairwise tensors
        result = torch.zeros(preds.shape[:-1], dtype=preds.dtype, device=preds.device)
        
        # Compute pairwise differences and accumulate
        for i in range(ens_size):
            for j in range(ens_size):
                if i != j:
                    # |pred_i - pred_j|
                    pairwise_diff = torch.abs(preds[..., i] - preds[..., j])
                    # error_i + error_j - coeff * |pred_i - pred_j|
                    result += abs_errors[..., i] + abs_errors[..., j] - (1 - epsilon) * pairwise_diff
                    del pairwise_diff
        
        return coef * result

    def forward(
        self,
        y_pred: torch.Tensor,
        y_target: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "sum",
        field_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        is_sharded = grid_shard_slice is not None
        if field_shape is not None:
            self.x_dim, self.y_dim = field_shape

        if self.ignore_nans:
            y_pred, y_target = self.mask_nans(y_pred, y_target)

        y_target = einops.rearrange(y_target, "bs t latlon v -> bs t v latlon")
        y_pred = einops.rearrange(y_pred, "bs t e latlon v -> bs t v latlon e")
        
        if self.no_autocast:
            with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
                crps = self._kernel_crps(y_pred, y_target, backend="naive")
        else:
            crps = self._kernel_crps(y_pred, y_target, backend="naive")

        crps = einops.rearrange(crps, "bs t v latlon -> bs t 1 latlon v")
        crps = self.scale(crps, scaler_indices, without_scalers=without_scalers, grid_shard_slice=grid_shard_slice)
        return self.reduce(crps, squash=squash, squash_mode=squash_mode, group=group if is_sharded else None)

    @property
    def name(self) -> str:
        return f"crps{self.alpha:.2f}"
