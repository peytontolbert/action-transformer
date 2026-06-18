import torch

from action_transformer.utils import get_sequence_lengths


def test_get_sequence_lengths_counts_timesteps_for_feature_sequences():
    sequences = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 3.0], [0.0, 0.0]],
            [[0.0, 0.0], [4.0, 0.0], [5.0, 6.0]],
        ]
    )

    lengths = get_sequence_lengths(sequences, padding_value=0)

    assert torch.equal(lengths, torch.tensor([2, 2]))
