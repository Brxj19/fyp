from __future__ import annotations

from pathlib import Path

import torch

from model.architecture import SignPoseGenerator

SEQ_LEN = 60
POSE_DIM = 225


class SignInferencePipeline:
    def __init__(self, checkpoint_path: str = "model/checkpoints/best_model.pth") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint_path, map_location=self.device)
        vocab = payload["vocab"]
        self.id_to_gloss = {index: gloss for gloss, index in vocab.items()}
        self.model = SignPoseGenerator(vocab_size=len(vocab)).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()

    def generate_sign(self, token_id: int) -> list[list[float]]:
        gloss_tokens = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        decoder_inputs = torch.zeros((1, SEQ_LEN, POSE_DIM), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            memory = self.model.encode(gloss_tokens)
            for step in range(SEQ_LEN):
                outputs = self.model.decode(decoder_inputs[:, : step + 1], memory)
                decoder_inputs[:, step] = outputs[:, -1]

        return decoder_inputs.squeeze(0).cpu().tolist()

    def generate_sequence(self, token_ids: list[int]) -> list[dict[str, object]]:
        sequence = []
        for token_id in token_ids:
            sequence.append(
                {
                    "token_id": token_id,
                    "gloss": self.id_to_gloss.get(token_id, "unknown"),
                    "keypoints": self.generate_sign(token_id),
                }
            )
        return sequence
