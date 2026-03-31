# mini-dist-gpt

This repo now includes a minimal FineWeb preprocessing path modeled on `qlabs-eng/slowrun`.

## Dataset choice

- Dataset: `HuggingFaceFW/fineweb`
- Subset: `sample-10BT`
- Split: `train`
- Access pattern: streaming

## Tokenizer choice

- Tokenizer package: OpenAI `tiktoken`
- Encoding name: `gpt2`
- Vocabulary size: `50,257`

FineWeb itself is raw text. In `slowrun`, the dataset is turned into tokens with the GPT-2 tokenizer, so the effective vocabulary comes from the tokenizer, not from FineWeb.
The `slowrun` preprocessing path also prefixes each document with GPT-2's `<|endoftext|>` token before concatenation, and the local script follows that convention.

## Local preprocessing

Run:

```bash
python prepare_fineweb.py --train-tokens 100000000 --val-tokens 10000000
```

This writes:

- `data/fineweb_train_tokens.npy`
- `data/fineweb_val_tokens.npy`

The local output is flat token arrays. `slowrun` itself writes chunked `.pt` files for its own dataloader, so if you want drop-in compatibility with `slowrun/train.py`, that is the next change to make.
