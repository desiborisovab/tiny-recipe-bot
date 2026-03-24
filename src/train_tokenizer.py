import argparse
import os

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from utils import ensure_dir


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<recipe>", "</recipe>"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer for recipe text.")
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, default=2000)
    parser.add_argument("--min_frequency", type=int, default=2)
    args = parser.parse_args()

    if not os.path.exists(args.corpus_path):
        raise FileNotFoundError(f"Corpus file not found: {args.corpus_path}")

    ensure_dir(args.tokenizer_dir)

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    tokenizer.train([args.corpus_path], trainer=trainer)
    tokenizer.save(os.path.join(args.tokenizer_dir, "tokenizer.json"))

    print(f"Tokenizer saved to {args.tokenizer_dir}/tokenizer.json")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()