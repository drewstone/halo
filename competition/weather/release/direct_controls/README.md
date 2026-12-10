# Independent conventional forecast receivers

The primary TinyQwen evaluator sends one independently delivered file per bulletin. This control uses the same 180 December daily-first bulletins and resets its predictive state between files. No previous bulletin is available to any decoder. The sibling revision experiment measures the different case where an office retains its previous bulletin.

The program physically encodes the entire panel with three controls and, after extracting each charged receiver into its own directory, decodes every frame and requires byte equality and the original SHA-256. The Linux x86-64 receiver uses glibc and a Python installation with standard zlib. The experiment used CPython 3.12.3, zlib 1.3 and Zstandard 1.5.5. These controls ran in the official Halo 1.3.0 filesystem. The sender used the host's Zstandard CLI. Binary receiver sizes depend on the compiler, C library and OS.

| Method | Contents of each transmitted frame | Additional receiver files |
| --- | --- | --- |
| PPMd7 order 10, 4 MiB prior | Native PPMd range bytes, uncompressed length, CRC32 and the actual 4-byte transmitted frame-length prefix | Decoder, order-setting shell driver, 4 MiB raw forecast prior |
| zstd-19 | Complete stock Zstandard frame with its content size and checksum | A native decoder statically linked to libzstd |
| DEFLATE-9 | Complete zlib-wrapped DEFLATE stream with the Adler-32 check | A Python decoder with the installed standard zlib |

The archive format for reported installation sizes is deterministic USTAR compressed with XZ level 9. Source-data receipts and notice documents accompany the research release. Installed frame counts exclude transport costs common to separate packet delivery. The fixed Q8 code reports its full magic, original length, SHA-256 and per-block framing. The comparison allows each conventional format to use its ordinary native checksum.

```sh
python3 build_ppmd.py /tmp/weather/warm_ppmd --sdk-cache /tmp/weather/7zip-source
python3 measure.py --panel "$PANEL" --ppmd /tmp/weather/warm_ppmd --prior "$WEATHER_PRIOR_XZ" --zstd "$(command -v zstd)" --output /tmp/weather/independent-controls
```

An existing, matching static libzstd can be supplied with `--zstd-static`. The output includes the actual decoder archives, complete frame byte streams, per-message lengths, encoded and restored hashes, software versions and the summary. The output directory must be new.

The dictionary is the fixed 4 MiB prefix of 822 publicly identified NWS products. Its SHA-256 is `1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025`. The dataset includes an independently recoverable compressed copy, its source file and its upstream receipt. The PPMd codec files identify Igor Pavlov and Dmitry Shkarin and specify public domain. Zstandard's BSD license is included. [7-Zip sources](https://github.com/ip7z/7zip/tree/d3296e39e1f1f92c7b41c0c3848e65640428d42d/C) · [Zstandard 1.5.5](https://github.com/facebook/zstd/releases/tag/v1.5.5)
