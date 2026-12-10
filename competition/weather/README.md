# Lossless weather delivery with TinyQwen3

A National Weather Service office sends new Area Forecast Discussions throughout the day. A subscriber may already hold the previous one. The experiment asks how many bytes a 1.8M-parameter language model can save when the subscriber must reconstruct every character exactly. The protocol was registered before retrieving the test forecasts. [Study design](PROTOCOL.md) · [Frozen update methods](revisions/protocol.json)

## Train from stock

Run in the official Halo 1.3.0 image. The first command reconstructs the exact weather-only training rows from the public NWS archives and pinned tokenizer. The training driver verifies the input and all five original stock files before native supervised fine-tuning. Outputs go outside the checkout.

```sh
python competition/weather/release/rebuild_weather.py --cache /tmp/nws-months --output /tmp/weather-training.jsonl
gzip -nc /tmp/weather-training.jsonl > /tmp/weather-training.jsonl.gz
python competition/weather/train.py /tmp/weather-training.jsonl.gz /tmp/weather-fit --device cpu
```

The submitted candidate was trained with the CPU invocation above. On a single H100 the driver also supports `--device cuda`. The run receipt records the actual device, resolved recipe, terminal checkpoint directory and weights hash. [Training configuration](sft.yaml) · [Native training receipt](evidence/cpu-training/native-run.json)

## Transmit and restore the test forecasts

```sh
python competition/weather/holdout.py /tmp/weather-test
python competition/weather/release/fixedqwen/score.py /path/to/checkpoint --panel /tmp/weather-test/direct.jsonl.gz --workers 3 --seed 42
```

The stock and trained checkpoints use the same integer decoder. Each score includes compressed model and code bytes for a cold installation, transmitted bytes for an installed receiver, and the SHA-256 of each frame. The dataset card includes the complete training inputs, independent test inputs and source records. The update experiment also accounts for the first paid bulletin per office and every subsequent reference. [Portable evaluator](release/README.md) · [Revision experiment](revisions/README.md) · [Independent conventional receivers](release/direct_controls/README.md)

The assembled archive also includes both checkpoints and the frozen judge. From any working directory in the Halo image, `bash "$HALO_WEATHER_RELEASE/reproduce.sh"` scores both models without a download. Set `HALO_WEATHER_RELEASE` to the unpacked archive directory. The output gives all 180 forecast hashes, the two transmitted-byte totals and the cost of each receiver.
