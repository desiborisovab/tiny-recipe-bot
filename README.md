# Tiny Recipe Bot

A small decoder-only Transformer trained from scratch on recipe data to generate recipe titles and cooking instructions from ingredient prompts.

This project demonstrates an end-to-end generative NLP pipeline on a focused domain:
- raw data preprocessing
- structured prompt formatting
- subword tokenization with BPE
- causal language model training
- autoregressive text generation

Rather than relying on a large pretrained model, this project builds the core pieces from the ground up to show how modern text generation systems work at a smaller scale.

---

## Overview

Large language models are usually trained on massive corpora and require significant compute. This project takes a narrower and more practical path: train a compact Transformer on a structured recipe dataset to learn the relationship between ingredients, titles, and instructions.

The model is trained to continue text in this format:

```text
<recipe>
Ingredients: chicken, garlic, lemon
Title:
```

and generate an output such as:

```text
Lemon Garlic Chicken Skillet
Instructions: season the chicken with salt and cook with garlic in olive oil until browned. add lemon juice, simmer briefly, and serve warm.
</recipe>
```

---

## Dataset

This project uses the Food.com recipe dataset from Kaggle.

Primary file:
- `RAW_recipes.csv`

Columns used:
- `name`
- `ingredients`
- `steps`

During preprocessing, the raw CSV is converted into a consistent training format:

```text
<recipe>
Ingredients: winter squash, mexican seasoning, mixed spice, honey, butter, olive oil, salt
Title: arriba baked winter squash mexican style
Instructions: make a choice and proceed with recipe depending on size of squash, cut into half or fourths remove seeds for spicy squash, drizzle olive oil or melted butter over each cut squash piece ...
</recipe>
```

This structure helps the model learn both recipe content and output format.

---

## Architecture

The project uses a small decoder-only Transformer trained from scratch in PyTorch.

Typical configuration:
- vocabulary size: 4000
- model dimension: 128
- attention heads: 4
- Transformer layers: 4
- feedforward dimension: 512
- maximum sequence length: 128

This size keeps the model lightweight enough for local experimentation while still demonstrating the core ideas behind autoregressive generation.

---

## Repository Structure

```text
tiny-recipe-bot/
├── data/
│   ├── RAW_recipes.csv
│   ├── train.txt
│   ├── train_split.txt
│   ├── val.txt
│   └── tokenizer/
│       └── tokenizer.json
│
├── outputs/
│   └── checkpoints/
│
├── src/
│   ├── prepare_data.py
│   ├── train_tokenizer.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── generate.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

---

## Environment Setup

This project targets **Python 3.10**.

### macOS / Linux

```
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows

```
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Project

### 1. Prepare the training corpus

Place `RAW_recipes.csv` in the `data/` directory, then run:

```
python src/prepare_data.py --input data/RAW_recipes.csv --output data/train.txt
```

For a smaller first run:

```
python src/prepare_data.py --input data/RAW_recipes.csv --output data/train.txt --max_rows 5000
```

---

### 2. Train the tokenizer

```
python src/train_tokenizer.py --corpus_path data/train.txt --tokenizer_dir data/tokenizer --vocab_size 4000
```

Expected output:

```
Tokenizer saved to data/tokenizer/tokenizer.json
Vocab size: 4000
```

---

### 3. Create training and validation splits

```
python - <<'PY'
from pathlib import Path

src = Path("data/train.txt")
text = src.read_text(encoding="utf-8").strip()

recipes = [r.strip() for r in text.split("\n\n") if r.strip()]
split_idx = int(len(recipes) * 0.9)

train_recipes = recipes[:split_idx]
val_recipes = recipes[split_idx:]

Path("data/train_split.txt").write_text("\n\n".join(train_recipes) + "\n", encoding="utf-8")
Path("data/val.txt").write_text("\n\n".join(val_recipes) + "\n", encoding="utf-8")

print(f"train: {len(train_recipes)}")
print(f"val: {len(val_recipes)}")
PY
```

---

### 4. Train the Transformer

```
python src/train.py \
  --train_path data/train_split.txt \
  --val_path data/val.txt \
  --tokenizer_dir data/tokenizer \
  --checkpoint_dir outputs/checkpoints \
  --batch_size 16 \
  --max_seq_len 128 \
  --epochs 10 \
  --d_model 128 \
  --n_heads 4 \
  --n_layers 4 \
  --d_ff 512 \
  --dropout 0.1 \
  --lr 3e-4 \
  --weight_decay 0.01 \
  --seed 42 \
  --log_every 100
```

If memory is tight, reduce:
- `batch_size` to 8
- `d_model` to 96
- `n_layers` to 3

---

### 5. Generate text

Check the script arguments first:

```
python src/generate.py -h
```

Then use a prompt such as:

```
<recipe>
Ingredients: chicken, garlic, lemon
Title:
```

Load the saved checkpoint and generate a continuation from that prompt.

---

## What This Project Demonstrates

### NLP Concepts
- subword tokenization
- byte-pair encoding
- causal language modeling
- autoregressive generation
- decoder-only Transformer design
- next-token prediction

### Machine Learning Skills
- preprocessing messy real-world text data
- building a reusable training corpus
- splitting train and validation data
- configuring experiments with tunable hyperparameters
- monitoring training and validation behavior
- checkpointing and inference

### Engineering Skills
- command-line training workflow
- modular project structure
- reproducible local setup
- configurable scripts for preprocessing, training, and generation

---

## Limitations

This is a small model trained from scratch, so it has expected limitations:
- outputs may be repetitive
- instructions may be less fluent than those from pretrained LLMs
- generation quality depends heavily on data cleaning
- training from scratch is practical here because the problem is narrow and structured

For many production applications, fine-tuning a pretrained model would be more practical than full scratch training.

---

## Future Improvements

Possible next steps:
- clean punctuation between instruction steps
- compare different tokenizer vocabulary sizes
- compare smaller and larger model configurations
- add temperature, top-k, or nucleus sampling
- build a simple Streamlit or Gradio interface
- compare this scratch-trained model with a fine-tuned pretrained baseline


---

## Key Takeaway

This project is a compact, practical study of how generative text models work under the hood. It focuses on the fundamentals: data structure, tokenization, sequence modeling, and generation.
