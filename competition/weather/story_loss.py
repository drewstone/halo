"""Measure where weather specialization costs next-token accuracy on the stock model's story domain."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

VALIDATION = "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"
TOKENIZER = "b43c4972b337a7cb89449c0e3051625756a62d4fcf97a2683a2852da2755f6d9"


@torch.inference_mode()
def score(model_dir, parquet, device):
    with parquet.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != VALIDATION:
            raise ValueError("Expected the pinned TinyStories validation Parquet")
    if hashlib.sha256((model_dir / "tokenizer.json").read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("Expected the registered TinyQwen vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA inference requested on a machine with no visible CUDA device")
    torch.set_float32_matmul_precision("highest")
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
        .to(device)
        .eval()
    )
    stories = next(pq.ParquetFile(parquet).iter_batches(batch_size=100, columns=["text"])).column(0).to_pylist()
    if len(stories) != 100:
        raise ValueError("Expected the first 100 validation stories")
    nll, tokens = 0.0, 0
    for story in stories:
        ids = tokenizer(
            story, add_special_tokens=False, truncation=True, max_length=256, return_tensors="pt"
        ).input_ids
        if ids.shape[1] < 2:
            raise ValueError("Cannot score a story with fewer than two tokens")
        ids = ids.to(device)
        logits = model(ids, use_cache=False).logits[0, :-1]
        nll += F.cross_entropy(logits.to(torch.float64), ids[0, 1:], reduction="sum").item()
        tokens += ids.shape[1] - 1
    return {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "stories": len(stories),
        "tokens_scored": tokens,
        "sum_nll_nats": nll,
        "nats_per_token": nll / tokens,
        "validation_sha256": VALIDATION,
        "tokenizer_sha256": TOKENIZER,
        "weights_sha256": hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("validation_parquet", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sys.stdout.write(json.dumps(score(args.model, args.validation_parquet, args.device), indent=2) + "\n")
