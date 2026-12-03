"""Model A: a 2-layer bidirectional LSTM over pose sequences.

Input is a ``(batch, seq_len, 99)`` sequence of hip-normalised landmarks; the
final hidden state of both directions is concatenated and passed through a
dropout + linear head to 12 class logits.  Trained from scratch (no pretraining)
with the recipe in ``config.POSE_TRAIN``.
"""

import torch
from torch import nn

from FinalProject import config


class PoseBiLSTM(nn.Module):
    """Bidirectional LSTM stroke classifier for pose sequences."""

    def __init__(
        self,
        feature_dim=config.POSE.feature_dim,
        hidden_size=config.POSE_TRAIN.hidden_size,
        num_layers=config.POSE_TRAIN.num_layers,
        dropout=config.POSE_TRAIN.dropout,
        num_classes=config.NUM_CLASSES,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden_size, num_classes))

    def forward(self, x):
        """Map a pose sequence batch to class logits.

        args:
            x: float tensor of shape ``(batch, seq_len, feature_dim)``
        outputs:
            logits of shape ``(batch, num_classes)``
        """
        _, (hidden, _) = self.lstm(x)
        # hidden: (num_layers * 2, batch, hidden); last layer's forward + backward.
        last = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.head(last)


def build_pose_bilstm(**kwargs):
    """Construct :class:`PoseBiLSTM` with the project defaults (override via kwargs)."""
    return PoseBiLSTM(**kwargs)
