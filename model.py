"""PyTorch LSTM sentiment classifier architecture."""

from __future__ import annotations

import torch
from torch import nn


class SentimentLSTM(nn.Module):
    """Embedding + bidirectional LSTM + single-logit classifier.

    The model returns one raw logit for the positive class. Use sigmoid at
    inference time to convert it into a probability.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        output_dim: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)

        # For a bidirectional LSTM, the final forward and backward states are
        # the last two hidden states in the stacked hidden tensor.
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        pooled = torch.cat((forward_hidden, backward_hidden), dim=1)
        logits = self.classifier(self.dropout(pooled))
        return logits.squeeze(1)
