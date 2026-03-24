"""
Loads a trained checkpoint and generates recipe text from a prompt using
temperature-scaled top-k sampling.

Usage:
    python generate.py \
        --tokenizer_dir  tokenizer/ \
        --checkpoint_path checkpoints/best_model.pt \
        --prompt "<recipe>" \
        --max_new_tokens 200 \
        --temperature 0.9 \
        --top_k 40
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import ModelConfig, TinyBot


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out all logits except the top-k, returning -inf for the rest."""
    if k <= 0:
        return logits
    values, _ = torch.topk(logits, k)
    threshold = values[:, -1].unsqueeze(-1)
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)


@torch.no_grad()
def generate(
    model: TinyBot,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 200,
    temperature: float = 0.9,
    top_k: int = 40,
) -> str:
    """
    Autoregressively sample tokens from the model.

    Args:
        model: Trained TinyBot instance in eval mode.
        tokenizer: Matching BPE tokenizer.
        prompt: Text to condition generation on.
        device: Torch device.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (lower = more deterministic).
        top_k: Restrict sampling to the top-k most likely tokens.

    Returns:
        Full decoded string (prompt + generated tokens).
    """
    encoding = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoding.ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("<eos>")

    for _ in range(max_new_tokens):
        context = input_ids[:, -model.config.max_seq_len :]
        logits, _ = model(context)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        next_logits = top_k_filter(next_logits, top_k)
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        if eos_id is not None and next_token.item() == eos_id:
            break

    return tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate recipes with a trained TinyBot model.")
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="<recipe>")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(os.path.join(args.tokenizer_dir, "tokenizer.json"))

    config_path = os.path.join(os.path.dirname(args.checkpoint_path), "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = ModelConfig(**json.load(f))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TinyBot(config)
    state = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    print(generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    ))


if __name__ == "__main__":
    main()