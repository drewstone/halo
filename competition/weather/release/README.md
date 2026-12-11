# Weather corpus and checkpoint scoring

The training corpus holds 71,462 NWS discussion fragments. This directory and its `sources/` folder reconstruct the canonical JSONL directly from the 225 office-month files. No account or token is required. The NWS source checks, tokenizer digests and output digests are fixed in the program.

```sh
python3 rebuild_weather.py --cache /tmp/nws-months --output /tmp/weather-training.jsonl
```

The Q8 scorer accepts a local TinyQwen3-1.8M checkpoint or a publicly accessible model ID pinned with `@<revision>`. Each JSONL evaluation record provides `id`, `text` and the SHA-256 of its original UTF-8 bytes in `sha256`. Give the scorer an NWS AFD panel, plain or gzipped. It rebuilds the integer receiver, produces each frame, and recovers the exact input from each frame with only the delivered receiver plus the platform C runtime and Python standard library. Linux x86-64 and macOS arm64 are supported. Installation costs depend on the target platform.

```sh
python3 fixedqwen/score.py "$MODEL" --panel "$PANEL" --workers 3 --seed 42 > /tmp/weather-score.json
```

On one machine, run both models at seeds 17, 42 and 83. The codec itself is deterministic. Each call builds and executes the complete path. `paired_offices.py` verifies that all repetitions of each arm produced the same actual frame hashes and receiver bytes, then computes the ratio of totals and 95% percentile interval over 10,000 office-cluster bootstrap resamples with NumPy seed 42.

```sh
python3 paired_offices.py --base /tmp/base-17.json /tmp/base-42.json /tmp/base-83.json --trained /tmp/trained-17.json /tmp/trained-42.json /tmp/trained-83.json
```

## Portable judge

The following package holds its exact panel, code and code license. `run_command.py` emits one command that works on the unmodified Halo checkout. It needs the immutable archive address, the archive SHA and the selected model. Public addresses must identify an immutable revision of a Hugging Face dataset. It supports file URLs and loopback HTTP for independent local tests.

```sh
python3 pack_judge.py --panel "$PANEL" --output /tmp/forecast-scorer.tar.gz
python3 run_command.py --url "$SCORER_URL" --sha256 "$SCORER_SHA" --workers 3
```

The single-model evaluation command reads `MODEL` unless a concrete checkpoint was supplied. To produce the competition comparison command, pass both immutable model IDs. The generated command names both checkpoints directly, downloads and verifies the scorer once, then returns complete JSON records for each checkpoint plus the measured frame and first-delivery savings. Both modes use seed 42 by default and accept an overriding `SEED` or `PYTHON`.

```sh
python3 run_command.py --url "$SCORER_URL" --sha256 "$SCORER_SHA" \
  --model "$TRAINED_AT_COMMIT" --compare-with "$BASE_AT_COMMIT" --workers 3
```

The official image already provides its dependencies. The working directory may be read-only because the command uses a temporary directory. The separate `package_holdout.py` function projects a completed, registered AFOS source corpus into Hugging Face Parquet for each entire test stream and its daily-first subset.

## Paired story-domain check

From either Halo checkout, set `HALO_WEATHER_RELEASE` to the unpacked release directory.

```sh
bash "$HALO_WEATHER_RELEASE/reproduce.sh" --retention
```

This command uses six CPU workers for the forecast frames and the visible CUDA device for both checkpoints' story losses. It reads both checkpoints and scorers from the release and downloads the pinned TinyStories validation file anonymously. For a disconnected run, append `--validation-url file:///absolute/path/to/validation.parquet` to use a byte-identical local copy. The JSON output includes each bulletin's frame and digest, both token losses and the reported devices. Set `SEED` to 17, 42 or 83 to replay an individual registered run. Running the script without arguments keeps the three-worker offline forecast comparison.

The optional `run_retention_command.py` generator emits one command for both the lossless comparison and the preregistered TinyStories retention test. The forecast encoder and decoder use the CPU. The 100-story check runs both full checkpoints on CUDA by default and records the actual GPU, compute capability, runtime, checkpoint SHA-256 and number of target tokens. The command fails if that device is unavailable. Specify `--device cpu` for an explicitly labeled CPU comparison.

```sh
python3 run_retention_command.py --url "$SCORER_URL" --sha256 "$SCORER_SHA" \
  --story-url "$STORY_CODE_URL" --model "$TRAINED_AT_COMMIT" --compare-with "$BASE_AT_COMMIT" \
  --workers 6 --device cuda
```

Host the unmodified `competition/weather/story_loss.py` at the pinned dataset path `judge/story_loss.py`, SHA-256 `7d6f434231465de5adf54fc9e5e9d86e8b8779e822cc7ef2f20f9bdc52166406`. The optional command retrieves TinyStories validation directly from revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` and verifies its SHA-256. A local byte-identical file is accepted with `--validation-url`. The dataset contains no redistributed story text. [Pinned TinyStories source](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data)

The NWS weather data and model licenses are described in their cards. The separable source in this directory is licensed under Apache 2.0. [Competition terms](https://whitecircle.com/halo/competition/terms.md) · [National Weather Service disclaimer](https://www.weather.gov/disclaimer)
