from typing import Tuple

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

from utils import read_text


class CausalTextDataset(Dataset):
    def __init__(self, text_path: str, tokenizer: Tokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = tokenizer.token_to_id("<pad>")
        self.bos_id = tokenizer.token_to_id("<bos>")
        self.eos_id = tokenizer.token_to_id("<eos>")

        text = read_text(text_path)
        encoded = tokenizer.encode(text)
        self.tokens = [self.bos_id] + encoded.ids + [self.eos_id]

        if len(self.tokens) <= max_seq_len:
            raise ValueError(
                f"Tokenized corpus is too small ({len(self.tokens)} tokens) for max_seq_len={max_seq_len}."
            )

    def __len__(self) -> int:
        return len(self.tokens) - self.max_seq_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[idx : idx + self.max_seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y