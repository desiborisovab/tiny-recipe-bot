from pathlib import Path
import random


def main():
    random.seed(42)

    src = Path("data/train.txt")
    text = src.read_text(encoding="utf-8").strip()

    recipes = [r.strip() for r in text.split("\n\n") if r.strip()]
    random.shuffle(recipes)

    split_idx = int(len(recipes) * 0.9)

    train_recipes = recipes[:split_idx]
    val_recipes = recipes[split_idx:]

    Path("data/train_split.txt").write_text(
        "\n\n".join(train_recipes) + "\n",
        encoding="utf-8"
    )
    Path("data/val.txt").write_text(
        "\n\n".join(val_recipes) + "\n",
        encoding="utf-8"
    )

    print(f"train: {len(train_recipes)}")
    print(f"val: {len(val_recipes)}")


if __name__ == "__main__":
    main()