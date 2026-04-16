from __future__ import annotations

import torch
from torch import nn


class SignPoseGenerator(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pose_dim: int = 225,
        d_model: int = 256,
        encoder_layers: int = 2,
        decoder_layers: int = 4,
        nhead: int = 8,
        max_len: int = 500,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pose_dim = pose_dim
        self.d_model = d_model

        self.gloss_embedding = nn.Embedding(vocab_size, d_model)
        self.gloss_positions = nn.Embedding(max_len, d_model)
        self.pose_projection = nn.Linear(pose_dim, d_model)
        self.pose_positions = nn.Embedding(max_len, d_model)

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=encoder_layers,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=decoder_layers,
        )
        self.output_projection = nn.Linear(d_model, pose_dim)
        self.output_activation = nn.Tanh()

    def encode(self, gloss_tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(gloss_tokens.size(1), device=gloss_tokens.device).unsqueeze(0)
        embedded = self.gloss_embedding(gloss_tokens) + self.gloss_positions(positions)
        return self.encoder(embedded)

    def decode(self, pose_inputs: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(pose_inputs.size(1), device=pose_inputs.device).unsqueeze(0)
        hidden = self.pose_projection(pose_inputs) + self.pose_positions(positions)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            pose_inputs.size(1), device=pose_inputs.device
        )
        decoded = self.decoder(hidden, memory, tgt_mask=tgt_mask)
        return self.output_activation(self.output_projection(decoded))

    def forward(self, gloss_tokens: torch.Tensor, pose_inputs: torch.Tensor) -> torch.Tensor:
        memory = self.encode(gloss_tokens)
        return self.decode(pose_inputs, memory)
