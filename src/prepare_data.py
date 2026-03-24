import argparse
import ast
import os
import re
import pandas as pd


def parse_list_cell(value):
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return []


def clean_text(text):
    text = str(text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def clean_ingredient(item):
    item = clean_text(item)
    item = item.strip("\"' ")
    return item


def clean_step(step):
    step = clean_text(step)
    step = step.strip("\"' ")
    if not step:
        return ""
    if step[-1] not in ".!?":
        step += "."
    return step


def build_recipe_text(row):
    title = clean_text(row.get("name", ""))

    ingredients_list = [clean_ingredient(x) for x in parse_list_cell(row.get("ingredients", ""))]
    ingredients_list = [x for x in ingredients_list if x]

    steps_list = [clean_step(x) for x in parse_list_cell(row.get("steps", ""))]
    steps_list = [x for x in steps_list if x]

    if not title or not ingredients_list or not steps_list:
        return None

    ingredients = ", ".join(ingredients_list)
    instructions = " ".join(steps_list)

    return (
        "<recipe>\n"
        f"Ingredients: {ingredients}\n"
        f"Title: {title}\n"
        f"Instructions: {instructions}\n"
        "</recipe>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to RAW_recipes.csv")
    parser.add_argument("--output", required=True, help="Path to output train.txt")
    parser.add_argument("--max_rows", type=int, default=None, help="Optional limit for debugging")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    if args.max_rows:
        df = df.head(args.max_rows)

    texts = []
    for _, row in df.iterrows():
        recipe_text = build_recipe_text(row)
        if recipe_text:
            texts.append(recipe_text)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n\n")

    print(f"Wrote {len(texts)} recipes to {args.output}")


if __name__ == "__main__":
    main()