from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split

from model.architecture import SignPoseGenerator
from model.dataset import WLASLPoseDataset
from model.loss import combined_pose_loss


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    gloss_tokens = torch.stack([item["gloss_tokens"] for item in batch], dim=0)
    decoder_inputs = torch.stack([item["decoder_inputs"] for item in batch], dim=0)
    targets = torch.stack([item["targets"] for item in batch], dim=0)
    return {
        "gloss_tokens": gloss_tokens,
        "decoder_inputs": decoder_inputs,
        "targets": targets,
    }


def evaluate(model: SignPoseGenerator, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            gloss_tokens = batch["gloss_tokens"].to(device)
            decoder_inputs = batch["decoder_inputs"].to(device)
            targets = batch["targets"].to(device)
            predictions = model(gloss_tokens, decoder_inputs)
            loss, _ = combined_pose_loss(predictions, targets)
            total += float(loss.detach().cpu())
            count += 1
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sign pose generator.")
    parser.add_argument("--keypoint-dir", default="data/keypoints")
    parser.add_argument("--vocab-path", default="data/vocab.json")
    parser.add_argument("--checkpoint", default="model/checkpoints/best_model.pth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = WLASLPoseDataset(args.keypoint_dir, args.vocab_path)
    if len(dataset) == 0:
        raise RuntimeError("No keypoint samples found. Run extraction first.")

    train_size = max(int((1.0 - args.val_split) * len(dataset)), 1)
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(args.seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    with Path(args.vocab_path).open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)

    model = SignPoseGenerator(vocab_size=len(vocab)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    best_val = float("inf")

    print(
        f"Training samples={len(train_set)} validation samples={len(val_set)} "
        f"batch_size={args.batch_size} seed={args.seed}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0

        for batch in train_loader:
            gloss_tokens = batch["gloss_tokens"].to(device)
            decoder_inputs = batch["decoder_inputs"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()
            predictions = model(gloss_tokens, decoder_inputs)
            loss, metrics = combined_pose_loss(predictions, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += metrics["total"]
            batches += 1

        train_loss = running_loss / max(batches, 1)
        val_loss = evaluate(model, val_loader, device) if len(val_set) > 0 else train_loss
        print(f"Epoch {epoch:03d} train={train_loss:.4f} val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            checkpoint_path = Path(args.checkpoint)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab,
                    "config": {"vocab_size": len(vocab)},
                },
                checkpoint_path,
            )


if __name__ == "__main__":
    main()
