from dataclasses import dataclass


GPT2_TOKENIZER_NAME = "gpt2"
GPT2_VOCAB_SIZE = 50_257
FINEWEB_DATASET_NAME = "HuggingFaceFW/fineweb"
FINEWEB_DATASET_SUBSET = "sample-10BT"


@dataclass
class GPTConfig:
    num_layers: int = 12
    num_heads: int = 12
    hidden_size: int = 768
    sequence_length: int = 1_024
    vocab_size: int = GPT2_VOCAB_SIZE
    tokenizer_name: str = GPT2_TOKENIZER_NAME
