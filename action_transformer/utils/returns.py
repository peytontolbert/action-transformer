from typing import Optional

import torch


def compute_returns_to_go(
    rewards: torch.Tensor,
    gamma: float = 1.0,
    mask: Optional[torch.Tensor] = None,
    time_dim: Optional[int] = None
) -> torch.Tensor:
    """Compute discounted returns-to-go along a sequence dimension.

    Args:
        rewards: Reward tensor. Common shapes are (batch, seq_len),
            (batch, agents, seq_len), or (batch, seq_len, reward_dim).
        gamma: Discount factor. Use 1.0 for undiscounted returns.
        mask: Optional boolean mask with the same shape as rewards, or the same
            shape without a trailing reward dimension. Invalid positions reset
            the running return and produce zero returns-to-go.
        time_dim: Dimension containing timesteps. Defaults to the last dimension,
            except for trailing singleton reward dimensions such as
            (batch, seq_len, 1), where it defaults to the second-to-last dimension.

    Returns:
        Tensor of returns-to-go with the same shape as rewards.
    """
    if gamma < 0:
        raise ValueError("gamma must be non-negative")

    if not torch.is_floating_point(rewards):
        rewards = rewards.to(dtype=torch.get_default_dtype())

    if time_dim is None:
        time_dim = -2 if rewards.dim() >= 3 and rewards.size(-1) == 1 else -1
    time_dim = time_dim % rewards.dim()
    rewards_by_time = rewards.movedim(time_dim, -1)
    returns_by_time = torch.zeros_like(rewards_by_time)
    running_return = torch.zeros_like(rewards_by_time[..., 0])

    if mask is not None:
        mask = mask.to(device=rewards.device, dtype=torch.bool)
        if mask.dim() == rewards.dim() - 1 and rewards.dim() > 1:
            mask = mask.unsqueeze(-1)
        if mask.shape != rewards.shape:
            mask = torch.broadcast_to(mask, rewards.shape)
        mask_by_time = mask.movedim(time_dim, -1)
    else:
        mask_by_time = None

    for step in range(rewards_by_time.size(-1) - 1, -1, -1):
        running_return = rewards_by_time[..., step] + gamma * running_return
        if mask_by_time is not None:
            valid = mask_by_time[..., step]
            running_return = torch.where(valid, running_return, torch.zeros_like(running_return))
        returns_by_time[..., step] = running_return

    return returns_by_time.movedim(-1, time_dim)
