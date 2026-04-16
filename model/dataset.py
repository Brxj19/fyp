from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class WLASLPoseDataset(Dataset):
    def __init__(self, keypoint_dir: str, vocab_path: str) -> None:
        self.keypoint_dir = Path(keypoint_dir)
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            self.vocab: dict[str, int] = json.load(handle)

        self.samples: list[tuple[Path, int]] = []
        for gloss, token_id in self.vocab.items():
            gloss_dir = self.keypoint_dir / gloss
            if not gloss_dir.exists():
                continue
            for npy_file in sorted(gloss_dir.glob("*.npy")):
                self.samples.append((npy_file, token_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path, token_id = self.samples[index]
        keypoints = np.load(path).astype(np.float32)
        decoder_input = np.zeros_like(keypoints)
        decoder_input[1:] = keypoints[:-1]
        return {
            "gloss_tokens": torch.tensor([token_id], dtype=torch.long),
            "decoder_inputs": torch.tensor(decoder_input, dtype=torch.float32),
            "targets": torch.tensor(keypoints, dtype=torch.float32),
        }
