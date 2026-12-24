from pathlib import Path

import torch
from torch.utils.data import DataLoader

from load_model import load_model
from train import MidiDataset, collate_fn


def evaluate_checkpoint(
    checkpoint_path: str = "checkpoint.pth",
    batch_size: int = 64,
    device: str | None = None,
    split: str = "auto",
    data_dir: str = "Training Data",
    seq_length: int = 20,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(data_dir)

    if split == "auto":
        test_exists = (data_dir / "X_test.npy").exists() and (data_dir / "y_test.npy").exists()
        split = "test" if test_exists else "train"

    if split not in {"train", "test"}:
        raise ValueError("split must be one of: auto, train, test")

    ds = MidiDataset(data_dir, split=split)
    if ds.X.ndim != 2:
        raise ValueError(
            f"Expected X data to have shape (samples, {seq_length}), "
            f"got {tuple(ds.X.shape)}"
        )
    if ds.X.shape[1] != seq_length:
        raise ValueError(
            f"Expected {seq_length} input notes, but {split} data contains "
            f"{ds.X.shape[1]} notes per sequence"
        )
    if len(ds) == 0:
        raise ValueError(f"{split} split contains no evaluation sequences")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = load_model(checkpoint_path, device=device)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for X, X_vel, X_dur, y, y_vel, y_dur in loader:
            X = X.to(device)
            X_vel = (X_vel.to(device) / 127.0) if X_vel is not None else None
            X_dur = X_dur.to(device) if X_dur is not None else None
            y = y.to(device)

            logits, _, _ = model(X, velocities=X_vel, durations=X_dur)
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.numel()

    acc = correct / total if total > 0 else 0.0
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Split used: {split}")
    print(f"Pattern: {seq_length} input notes -> 1 next-note pitch")
    print(f"Evaluation sequences: {len(ds)}")
    print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    return acc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a saved model checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pth", help="Path to checkpoint file")
    parser.add_argument("--batch-size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--device", type=str, default=None, help="Device to use, e.g. cpu or cuda")
    parser.add_argument("--split", type=str, default="auto", choices=["auto", "train", "test"], help="Which split to evaluate: auto, train, or test")
    parser.add_argument("--data-dir", type=str, default="Training Data", help="Directory containing the X/y NumPy arrays")
    parser.add_argument("--seq-length", type=int, default=20, help="Number of input notes per prediction")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        device=args.device,
        split=args.split,
        data_dir=args.data_dir,
        seq_length=args.seq_length,
    )
