"""Train TinyQwen on the registered weather corpus using Halo's native bake and SFT entry points."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONFIG = HERE / "sft.yaml"
TRAIN_SHA = "e7f8f3a262a4f4e9c8323fa63dc72cc480b2ea788fe1e8c394e4cb88590c961f"
STOCK = {
    "config.json": "c575affa5ec071851f67cc17781e3de6fa8937592cac47395032b18da3ef07e9",
    "generation_config.json": "28add440a0726cb65a3b9f63d6b41ebdd6c253de4deb5b7337ed3716eb68b9b5",
    "model.safetensors": "7b2bc4d7350d9630d09aecd54c60cd4b079c8a54721acafea74f2c87268b712f",
    "tokenizer.json": "b43c4972b337a7cb89449c0e3051625756a62d4fcf97a2683a2852da2755f6d9",
    "tokenizer_config.json": "4f08e6ceac2baf549cc8125fa18f6f7b41ff4f96b151f74e6ba6241e0ef6274b",
}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write_receipt(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Published weather-training.jsonl.gz")
    parser.add_argument("output", type=Path, help="New output directory outside the repository")
    parser.add_argument("--model-dir", type=Path, help="Optional pinned stock snapshot for an offline run")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(REPO):
        raise ValueError("Use a new directory outside the checkout")
    cfg = yaml.safe_load(CONFIG.read_bytes())
    model = args.model_dir
    if model is None:
        model = Path(
            snapshot_download(
                cfg["model_name_or_path"], revision=cfg["model_revision"], token=False, allow_patterns=list(STOCK)
            )
        )
    model = model.resolve()
    for name, expected in STOCK.items():
        if digest(model / name) != expected:
            raise ValueError(f"Stock model file failed verification: {name}")
    if args.device == "cuda":
        if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
            raise ValueError("The registered CUDA run requires one visible H100")
        hardware = torch.cuda.get_device_name(0)
    else:
        hardware = next(
            (
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            "x86_64 CPU",
        )
    output.mkdir(parents=True, exist_ok=True)
    receipt_file = output / "run.json"
    receipt = {
        "started_utc": datetime.now(UTC).isoformat(),
        "complete": False,
        "model": cfg["model_name_or_path"],
        "revision": cfg["model_revision"],
        "device": args.device,
        "hardware": hardware,
        "torch": str(torch.__version__),
        "config_sha256": digest(CONFIG),
        "training_driver_sha256": digest(Path(__file__)),
        "native_sft_sha256": digest(REPO / "scripts/training/sft.py"),
        "base_weights_sha256": STOCK["model.safetensors"],
        "corpus_sha256": TRAIN_SHA,
    }
    with receipt_file.open("x") as out:
        json.dump(receipt, out)
    start = time.monotonic()
    try:
        corpus = output / "weather.jsonl"
        with gzip.open(args.corpus, "rb") as src, corpus.open("xb") as dst:
            rows = 0
            for line in src:
                row = json.loads(line)
                if not isinstance(row.get("text"), str) or not row["text"]:
                    raise ValueError(f"Missing text at row {rows}")
                dst.write(line)
                rows += 1
        if rows != 71_462 or corpus.stat().st_size != 28_532_686 or digest(corpus) != TRAIN_SHA:
            raise ValueError("Published weather rows do not match the registered corpus")
        prepared = output / "prepared"
        checkpoints = output / "checkpoints"
        bake = [
            sys.executable,
            "scripts/before_training/prepare_dataset.py",
            "--input",
            str(corpus),
            "--output",
            str(prepared),
            "--model_name_or_path",
            str(model),
            "--mode",
            "text",
            "--text_field",
            "text",
            "--append_eos",
            "true",
            "--max_length",
            str(cfg["max_length"]),
            "--test_size",
            "0",
            "--num_proc",
            "2",
        ]
        resolved = cfg | {
            "model_name_or_path": str(model),
            "dataset": str(prepared),
            "output_dir": str(checkpoints),
            "use_cpu": args.device == "cpu",
        }
        run_config = output / "resolved-sft.yaml"
        run_config.write_text(yaml.safe_dump(resolved, sort_keys=False))
        entry = "scripts/training/sft.py" if args.device == "cuda" else "competition/weather/cpu_sft.py"
        receipt["training_entry_sha256"] = digest(REPO / entry)
        train = [sys.executable, entry, str(run_config)]
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
        if args.device == "cpu":
            env["HALO_TORCH_NUM_THREADS"] = "8"
            receipt["halo_cpu_threads"] = 8
        receipt.update(rows=rows, commands={"bake": bake, "train": train})
        for name, command in receipt["commands"].items():
            receipt["stage"] = name
            write_receipt(receipt_file, receipt)
            sys.stdout.write(f"Starting native Halo {name}\n")
            sys.stdout.flush()
            since = time.monotonic()
            subprocess.run(command, env=env, cwd=REPO, check=True)
            receipt[f"{name}_seconds"] = time.monotonic() - since
        states = sorted(
            checkpoints.glob("checkpoint-*/trainer_state.json"),
            key=lambda p: int(p.parent.name.removeprefix("checkpoint-")),
        )
        if not states:
            raise RuntimeError("Native SFT did not save a checkpoint")
        state = json.loads(states[-1].read_bytes())
        if state["global_step"] != state["max_steps"] or abs(state["epoch"] - cfg["num_train_epochs"]) > 0.001:
            raise RuntimeError("Native SFT did not complete the registered schedule")
        weights = states[-1].parent / "model.safetensors"
        receipt.update(
            complete=True,
            steps=state["global_step"],
            epoch=state["epoch"],
            final_checkpoint=str(weights.parent.relative_to(output)),
            weights_sha256=digest(weights),
            weights_bytes=weights.stat().st_size,
        )
        sys.stdout.write(json.dumps({k: receipt[k] for k in ("steps", "epoch", "weights_sha256")}) + "\n")
    finally:
        receipt.update(ended_utc=datetime.now(UTC).isoformat(), elapsed_seconds=time.monotonic() - start)
        write_receipt(receipt_file, receipt)


if __name__ == "__main__":
    main()
