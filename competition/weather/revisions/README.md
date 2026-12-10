# Lossless forecast subscriptions

A subscriber receives the first Area Forecast Discussion from each office in full. Later bulletins can copy any exact span from the same office’s most recently received bulletin. The decoder reconstructs every byte, including whitespace. The first four bytes of each record give its length. The following 16 identify the office, mode, reference CRC32, restored CRC32 and restored length.

For inserted text, TinyQwen supplies integer token probabilities to an arithmetic coder. Mode Q codes the joined insertions. Mode C restarts at each insertion, reconstructing up to 32 context tokens from its previous 96 output bytes. The sender encodes every eligible alternative and transmits the shortest. The matched stock and trained stacks share the conventional candidates, native model runtime, byte vocabulary and frame format.

## Measure a feed

Run the sender on x86-64 Linux with CPython 3.12, the Hugging Face tokenizers sender library, a C compiler, libzstd-dev, zstd, xdelta3 and liblzma. The receiver assumes CPython's standard library and the system C runtime. Its measured archive contains the rest of its decoder, library, vocabulary, prior and weights according to the selected arm.

Prepare the assets once. The stock and trained packet arguments refer to the corresponding fixed-point Q8 model receiver archives. The nine pinned 7-Zip source files are fetched and hash-checked unless a local source directory is provided with `--sdk`.

```sh
python prepare_assets.py /tmp/revision-assets \
  --stock-q8 /data/stock/decoder.tar.xz \
  --trained-q8 /data/trained/decoder.tar.xz \
  --tokenizer /data/stock/tokenizer.json \
  --xdelta3 /usr/bin/xdelta3
python evaluate.py /data/panel/manifest.jsonl /tmp/revision-run \
  --assets /tmp/revision-assets --jobs 6
python adjudicate.py /data/panel/manifest.jsonl /tmp/revision-run /tmp/revision-results
```

Each JSONL manifest row provides the three-letter `group`, file `path` relative to the manifest, source length in `bytes` and `sha256`. Rows must be in chronological order. The sender verifies the original digest. Fresh receiver processes consume only the shipped receiver files and each office’s stream. Each arm retains its receiver archive, concatenated wire stream, per-message record and aggregate receipt. Adjudication checks every frame boundary, reference, source digest and exact result before publishing its office-cluster bootstrap.

## Replay the first update

The subscriber can restore the earliest update from a chosen office directly from the physical wire. It requires the installed archive and the transmitted bytes. This example extracts the first two MTR records and returns the second original bulletin.

```sh
python replay_subscriber_example.py /tmp/revision-run/pooled-trained-stack/receiver.tar.xz \
  /tmp/revision-run/pooled-trained-stack/updates.bin --office MTR --emit /tmp/forecast.txt
```

## Reproduce the registered installation

The default `--receiver-source measured` packs the exact Python sources from the preregistered receiver. They are available for inspection and standalone use in `wire-v1/receiver-sources.tar.xz` and in the original research snapshot under `competition/weather/revisions`. Their individual hashes and source commit are in `wire-v1/provenance.json`. The release sender, analysis and receiver implementations here are maintained as readable source. The measured wire, candidate decisions and cold installation sizes can be reproduced while preserving the original compressed source lengths.

To deploy the readable receiver, pass `--receiver-source readable` to the same evaluation command. This alternative charges the archive it actually sends. `verify_release.py` checks an independently encoded release run against the registered result, compares every candidate measurement except timing, and replays the complete original wire through a separately unpacked readable receiver. It records the two measured installation sizes and their hashes.

```sh
python verify_release.py /data/panel/manifest.jsonl /data/registered-run \
  /tmp/revision-run /tmp/release-equivalence.json --assets /tmp/revision-assets \
  --jobs 6 --arms pooled-no-model pooled-plain4m-ppm pooled-pretrained-q8 pooled-pretrained-stack
```

## Public materials

The 4 MiB conventional prefix is the start of a verified concatenation of 822 public January–September 2026 weather products. Its SHA-256 is `1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025`. Each product identifier, byte length and SHA-256 is in `native/office-primer-sources.csv.gz`. Rebuild with `python build_weather_prior.py /tmp/weather.prior`. The smaller prefix is the first 1 MiB of those same bytes. [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/wx/afos/)

The native conventional decoders use PPMd7 order 10 and Zstandard. The independent delta controls use xdelta3 VCDIFF, with and without its LZMA secondary compressor. The exact distribution versions, archive and binary hashes are in the study's dependency manifests. [PPMd7 source](https://github.com/ip7z/7zip/tree/d3296e39e1f1f92c7b41c0c3848e65640428d42d/C) · [Zstandard](https://github.com/facebook/zstd) · [xdelta](https://github.com/jmacd/xdelta)
