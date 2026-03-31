import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
import tiktoken

from config import (
    FINEWEB_DATASET_NAME,
    FINEWEB_DATASET_SUBSET,
    GPT2_TOKENIZER_NAME,
)


def encode_documents(dataset_iter, encoder, target_tokens):
    token_ids = []
    total_tokens = 0
    eot_token = encoder._special_tokens["<|endoftext|>"]

    for sample in dataset_iter:
        doc_tokens = [eot_token] + encoder.encode_ordinary(sample["text"])
        if not doc_tokens:
            continue

        token_ids.extend(doc_tokens)
        total_tokens += len(doc_tokens)
        if total_tokens >= target_tokens:
            break

    if total_tokens < target_tokens:
        raise RuntimeError(
            f"Only collected {total_tokens:,} tokens, expected at least {target_tokens:,}."
        )

    return np.asarray(token_ids[:target_tokens], dtype=np.uint16)


def write_array(path, token_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, token_ids, allow_pickle=False)


def preprocess(train_tokens, val_tokens, output_dir):
    encoder = tiktoken.get_encoding(GPT2_TOKENIZER_NAME)
    dataset = load_dataset(
        FINEWEB_DATASET_NAME,
        name=FINEWEB_DATASET_SUBSET,
        split="train",
        streaming=True,
    )
    dataset_iter = iter(dataset)

    val_ids = encode_documents(dataset_iter, encoder, val_tokens)
    train_ids = encode_documents(dataset_iter, encoder, train_tokens)

    write_array(output_dir / "fineweb_val_tokens.npy", val_ids)
    write_array(output_dir / "fineweb_train_tokens.npy", train_ids)

    print(f"Tokenizer: {GPT2_TOKENIZER_NAME}")
    print(f"Vocab size: {encoder.n_vocab:,}")
    print(f"Saved validation tokens to {output_dir / 'fineweb_val_tokens.npy'}")
    print(f"Saved training tokens to {output_dir / 'fineweb_train_tokens.npy'}")


def main():
    parser = argparse.ArgumentParser(
        description="Stream FineWeb and tokenize it with the GPT-2 tokenizer."
    )
    parser.add_argument("--train-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    preprocess(
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
