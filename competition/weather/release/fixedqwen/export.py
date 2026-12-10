"""Export the TinyQwen3-1.8M weights and byte vocabulary used by the integer decoder."""

import json
import struct
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

ARCHITECTURE = {
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 1024,
    "max_position_embeddings": 256,
    "hidden_act": "silu",
    "tie_word_embeddings": True,
    "attention_bias": False,
    "eos_token_id": 3,
}


def token_bytes(tokenizer_path):
    tokenizer = json.loads(tokenizer_path.read_text())
    if tokenizer["model"]["type"] != "BPE" or tokenizer["decoder"]["type"] != "ByteLevel" or tokenizer["normalizer"]:
        raise ValueError("Expected the original TinyQwen3 byte-level BPE tokenizer")
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    # GPT-2 byte-level BPE uses printable Unicode stand-ins for bytes outside this set.
    inverse = {chr(value): value for value in visible}
    for index, value in enumerate(b for b in range(256) if b not in visible):
        inverse[chr(256 + index)] = value
    special = {token["id"]: token["content"].encode("utf-8") for token in tokenizer["added_tokens"]}
    vocabulary = sorted(tokenizer["model"]["vocab"].items(), key=lambda pair: pair[1])
    pieces = [special[i] if i in special else bytes(inverse[c] for c in text) for text, i in vocabulary]
    if len(pieces) != ARCHITECTURE["vocab_size"] or len({p[0] for p in pieces if len(p) == 1}) != 256:
        raise ValueError("The byte vocabulary must represent each of the 256 input bytes")
    return pieces


def write_matrix(output, tensor, peak_integer):
    weights = tensor.float().numpy().astype(np.float64)
    peak = np.max(np.abs(weights), axis=1)
    scale = np.where(peak > 0, peak / peak_integer, 1 / (1 << 20))
    quantized = np.asarray(np.clip(np.rint(weights / scale[:, None]), -peak_integer, peak_integer), dtype="i1")
    max_sum = np.max(np.sum(np.abs(quantized.astype(np.int64)), axis=1))
    if max_sum * 32768 >= 2**31:
        raise ValueError("A row exceeds the signed 32-bit dot-product bound")
    row_scales = np.maximum(1, np.rint(scale * (1 << 20)))
    if not np.isfinite(row_scales).all() or np.max(row_scales) > np.iinfo(np.int32).max:
        raise ValueError("Invalid Q20 row scale")
    output.write(row_scales.astype("<i4").tobytes())
    output.write(quantized.tobytes())


def write_norm(output, tensor):
    scaled = np.rint(tensor.float().numpy().astype(np.float64) * 1024)
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) > 32767:
        raise ValueError("Layer norm exceeds the Q10 activation range")
    output.write(np.asarray(scaled, dtype="<i2").tobytes())


def export(checkpoint: Path, directory: Path, weight_bits: int = 8):
    if weight_bits not in (4, 8):
        raise ValueError("Only symmetric four-bit and eight-bit row quantizers are supported")
    peak_integer = (1 << (weight_bits - 1)) - 1
    config = json.loads((checkpoint / "config.json").read_text())
    if any(config.get(name) != expected for name, expected in ARCHITECTURE.items()):
        raise ValueError("This decoder supports the pinned TinyQwen3-1.8M architecture")
    if config.get("rms_norm_eps") != 1e-6 or config.get("rope_parameters", {}).get("rope_type") != "default":
        raise ValueError("The integer normalization and rotary tables require the original model settings")
    weights = load_file(checkpoint / "model.safetensors")
    with (directory / "model.q8").open("xb") as output:
        output.write(b"QWQ1")
        write_matrix(output, weights["model.embed_tokens.weight"], peak_integer)
        for index in range(ARCHITECTURE["num_hidden_layers"]):
            prefix = f"model.layers.{index}."
            for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
                write_norm(output, weights[prefix + name + ".weight"])
            for name in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                write_matrix(output, weights[prefix + name + ".weight"], peak_integer)
        write_norm(output, weights["model.norm.weight"])
        frequencies = config["rope_parameters"]["rope_theta"] ** (-np.arange(0, 64, 2, dtype=np.float64) / 64)
        angles = np.arange(255, dtype=np.float64)[:, None] * frequencies[None, :]
        for values in (np.cos(angles), np.sin(angles)):
            output.write(np.asarray(np.clip(np.rint(values * 32768), -32768, 32767), dtype="<i2").tobytes())
        # Both hosts receive the same exponential and rotary lookup tables.
        exponential = np.rint(np.exp(-np.arange(16385, dtype=np.float64) / 1024) * (1 << 23))
        output.write(exponential.astype("<u4").tobytes())
    with (directory / "pieces.bin").open("xb") as output:
        for piece in token_bytes(checkpoint / "tokenizer.json"):
            output.write(struct.pack("<H", len(piece)) + piece)
