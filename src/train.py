"""
Trains a small decoder-only Transformer on recipe text using a sliding-window
causal language modeling objective. Saves the best checkpoint (by validation
loss) and a 'latest' checkpoint after every epoch.

Usage:
    python train.py \
        --train_path data/train_split.txt \
        --val_path   data/val.txt \
        --tokenizer_dir tokenizer/ \
        --checkpoint_dir checkpoints/
"""

import argparse
import math
import os

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm

from dataset import CausalTextDataset
from model import ModelConfig, TinyBot
from utils import ensure_dir, save_json, set_seed


def evaluate(model: TinyBot, loader: DataLoader, device: torch.device) -> float:
    """Compute mean cross-entropy loss over the validation set."""
    model.eval()
    total_loss, total_steps = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            _, loss = model(x.to(device), y.to(device))
            total_loss += loss.item()
            total_steps += 1
    return total_loss / max(total_steps, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny decoder-only Transformer for recipe generation."
    )
    # Data
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    # Model
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    # Training
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.checkpoint_dir)

    tokenizer = Tokenizer.from_file(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    vocab_size = tokenizer.get_vocab_size()

    train_ds = CausalTextDataset(args.train_path, tokenizer, args.max_seq_len)
    val_ds = CausalTextDataset(args.val_path, tokenizer, args.max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = TinyBot(config).to(device)
    print(f"Model parameters: {model.num_parameters:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    save_json(
        {
            "vocab_size": vocab_size,
            "max_seq_len": args.max_seq_len,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
        },
        os.path.join(args.checkpoint_dir, "config.json"),
    )

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        progress = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}")
        for step, (x, y) in progress:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            running_loss += loss.item()
            if step % args.log_every == 0 or step == len(train_loader):
                avg = running_loss / step
                progress.set_postfix(train_loss=f"{avg:.4f}", ppl=f"{math.exp(avg):.2f}")

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} ppl={math.exp(train_loss):.2f} | "
            f"val_loss={val_loss:.4f} ppl={math.exp(val_loss):.2f}"
        )

        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "latest_model.pt"))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"  ✓ New best model saved → {best_path}")

        scheduler.step()
        print(f"  LR → {scheduler.get_last_lr()[0]:.2e}")


if __name__ == "__main__":
    main()