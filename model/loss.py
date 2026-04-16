from __future__ import annotations

import torch
import torch.nn.functional as F


def temporal_difference(sequence: torch.Tensor) -> torch.Tensor:
    return sequence[:, 1:] - sequence[:, :-1]


def combined_pose_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    velocity_weight: float = 0.5,
    acceleration_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    mse = F.mse_loss(predictions, targets)
    pred_vel = temporal_difference(predictions)
    target_vel = temporal_difference(targets)
    vel = F.mse_loss(pred_vel, target_vel)

    pred_acc = temporal_difference(pred_vel)
    target_acc = temporal_difference(target_vel)
    acc = F.mse_loss(pred_acc, target_acc)

    total = mse + velocity_weight * vel + acceleration_weight * acc
    metrics = {
        "mse": float(mse.detach().cpu()),
        "velocity": float(vel.detach().cpu()),
        "acceleration": float(acc.detach().cpu()),
        "total": float(total.detach().cpu()),
    }
    return total, metrics
