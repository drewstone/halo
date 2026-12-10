# Lossless forecast updates

A subscriber keeps each office’s most recently reconstructed Area Forecast Discussion. Every new record contains its office, update mode, length and checksums of both the reference and the new bulletin. The first bulletin per office travels in full with DEFLATE compression. Later records may copy bytes from that office’s previous bulletin.

The neural receiver range-codes inserted text using TinyQwen. One mode conditions each insertion on up to 32 tokens from the preceding 96 reconstructed bytes. Both endpoints independently recover those tokens. The sender compares the physical frames available to its receiver and transmits the shortest, with a deterministic tie rule. The classical receiver gets the identical menu of conventional candidates. The matched stock neural receiver differs from the trained one only in its weights.

## Reproduction

Run the following on x86-64 Linux with CPython 3.12, the encoder’s Hugging Face `tokenizers` package, Zstandard, xdelta3, a C compiler, libzstd-dev and liblzma. The subscriber uses CPython’s standard library and the C runtime. Every additional decoder, model, prior and library used by the selected arm is included in the measured receiver archive.

```sh
python prepare_assets.py /tmp/revision-assets \
  --stock-q8 /path/to/stock/decoder.tar.xz \
  --trained-q8 /path/to/trained/decoder.tar.xz \
  --tokenizer /path/to/stock/tokenizer.json \
  --xdelta3 /usr/bin/xdelta3
python evaluate.py /data/manifest.jsonl /tmp/revision-run --assets /tmp/revision-assets --jobs 6
python adjudicate.py /data/manifest.jsonl /tmp/revision-run /tmp/revision-results
```

Each manifest line has `group` for the three-letter office code, `path` relative to the manifest, `sha256` and `bytes`. The file lists all bulletins in chronological order. A fresh subscriber process at each office can reconstruct its entire stream from the receiver archive and the transmitted frames. Its inputs contain no publisher files.

Each receiver directory contains `receiver.tar.xz`, `updates.bin`, `per-message.jsonl` and `receipt.json`. The per-message receipt records the original hash, restored hash, preceding message hash, wire hash, length and transmitted mode. `adjudicate.py` checks those records and their frame boundaries directly before producing the full table and office-cluster bootstrap comparisons.

## Conventional prior

The included 4 MiB dictionary is the prefix of 822 verified public weather products from January–September 2026. The source manifest names the Iowa Environmental Mesonet product identifier, size and SHA-256 of every product. The 1 MiB version uses the first 1,048,576 bytes of this same bank. The public reconstruction checks every constituent product before concatenation and verifies the resulting dictionary digest.

```sh
python build_weather_prior.py /tmp/weather.prior
sha256sum /tmp/weather.prior
```

The expected SHA-256 is `1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025`. The development results refer to the exploratory checkpoint used to design the wire format on June 1, 2025 weather. The frozen test protocol calls for a new weather-only checkpoint and its matched stock model.
