# Can a tiny model reduce the bytes needed to deliver a forecast?

A receiver must recover every bulletin byte, including original whitespace and control characters. We will report two different quantities. One is the full length of the frames sent to an installed receiver. The other adds the one-time bytes for the decoder, tokenizer, model or dictionary distributed to a new receiver. Runtime dependencies already present on the specified platform will be listed. Lower is better.

## Training and candidate selection

The only training input is the publicly releasable NWS weather JSONL, SHA-256 `e7f8f3a262a4f4e9c8323fa63dc72cc480b2ea788fe1e8c394e4cb88590c961f`, containing 71,462 text rows. Initialize all weights from public TinyQwen3-1.8M-Base revision `0cd1910958db7ddf90760a050001b92b6c5a0ffc`. Use native Halo SFT with the accompanying config, plain text plus EOS, max length 256, no packing, two epochs, batch 128, seed 42 and no test split. Use the terminal H100 checkpoint if the authorized H100 completes, otherwise report the terminal owned CPU checkpoint and the actual hardware. We choose neither the device nor the weights based on held-out scores. The former mixed-corpus checkpoint and any dictionary distilled from it are ineligible for these measurements.

## Holdout and exactness

Use unmodified Area Forecast Discussions (AFD) from IEM's AFOS ZIP archive for the 60 identifiers in `offices.txt`, from 2026-12-03 00:00 through 2026-12-06 00:00 UTC exclusive. These offices and dates are separate from the training sources. Sort by issuance minute, product ID and raw SHA-256. Keep the first occurrence of each unique raw SHA-256. Record missing office-days, original URLs, hashes, byte lengths, exact and near-duplicate audit and reconstruction failures. Never select by difficulty or model score. Shared bulletin templates are expected and will be quantified. These previously issued records are held out from development.

## Independent bulletins

The primary post-training metric is the total bytes of the actual, independently decodable fixed-Q8 range-coded frames for the first eligible bulletin from each office on each UTC day. Compare stock and terminal weights with identical tokenizer, integer inference, frame format and input order. Run the complete encoder and decoder three times per model on the same host, checking every decoded SHA-256. Give totals and savings with a paired 95% percentile interval from 10,000 bootstrap samples of offices, using seed 42 and recomputing the ratio of totals each time. Context for deployment includes a strong conventional PPMd receiver with a forecast primer, standalone zstd and DEFLATE, plus each receiver's package size and wall time where available.

## Successive updates

Send every eligible bulletin in chronological order. The initial bulletin of each office is an entirely paid transmission. Subsequent updates can reference only the last decoded bulletin of that office. Apply the identical policy to conventional and neural receivers and charge every frame byte, recipe/route byte and initial seed. Compare a fixed copy/insert pipeline conditional on trained versus stock weights with DEFLATE on the same residual, standalone PPMd, and real zstd patch-from with the same previous bulletin. Additional methods may be selected on June or October development bulletins only, with the executable design frozen before release of these test data to the method developer. Report all frozen arms, frequency of each route, installed and cold bytes, and a paired office interval. Report the observed workload needed to recover the extra installation cost if a payload saving exists. Where the compressed message protocol uses an outer length prefix or relies on a preinstalled runtime, specify and account for that assumption on both sides.

A practical win requires fewer delivered bytes than the strongest measured conventional competitor under the stated receiver conditions. An improvement on stock establishes a narrower post-training result. We will report either outcome, including losses. A secondary specialization check compares token-weighted next-token loss of both checkpoints on the first 100 validation rows of roneneldan/TinyStories, revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, using the first 256 tokens per story, and reports the number actually scored.

## Execution record

The unmodified single-rank launcher in the registered Halo base addresses an NVIDIA device even when loading a pretrained text model with CPU training selected. The CPU fallback therefore uses Halo's same pretrained loader with explicit CPU placement, native collator, DistributedSFTTrainer and training loop. Its eight-thread setting changes the GPU-oriented one-thread default. Only the scheduled two-epoch result from this CPU run is eligible as fallback. The decision was made before computing any score with the new weights. The H100 path uses the standard launcher.
