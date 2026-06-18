import torch

from action_transformer.utils import compute_returns_to_go


def test_compute_returns_to_go_undiscounted():
    rewards = torch.tensor([[1.0, 0.0, 2.0, 3.0]])

    returns_to_go = compute_returns_to_go(rewards)

    assert torch.equal(returns_to_go, torch.tensor([[6.0, 5.0, 5.0, 3.0]]))


def test_compute_returns_to_go_discounted():
    rewards = torch.tensor([[1.0, 2.0, 3.0]])

    returns_to_go = compute_returns_to_go(rewards, gamma=0.5)

    assert torch.allclose(returns_to_go, torch.tensor([[2.75, 3.5, 3.0]]))


def test_compute_returns_to_go_resets_on_masked_positions():
    rewards = torch.tensor([[1.0, 2.0, 10.0]])
    mask = torch.tensor([[True, True, False]])

    returns_to_go = compute_returns_to_go(rewards, mask=mask)

    assert torch.equal(returns_to_go, torch.tensor([[3.0, 2.0, 0.0]]))


def test_compute_returns_to_go_infers_trailing_reward_dimension():
    rewards = torch.tensor([[[1.0], [0.0], [2.0]]])

    returns_to_go = compute_returns_to_go(rewards)

    assert torch.equal(returns_to_go, torch.tensor([[[3.0], [2.0], [2.0]]]))
