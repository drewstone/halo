# Lossless delivery of weather forecast revisions

**Track** `ft-hf` · **Model** `MehTheHedgehog/TinyQwen3-1.8M-Base` · **Public branch** [ft-hf-weather-entry](https://github.com/drewstone/halo/tree/ft-hf-weather-entry) · [Post on X](https://x.com/zknark/status/2131293263974088864).

A National Weather Service subscriber often has the previous forecast. Our sender copies unchanged passages and range-codes new text with a weather-trained 1.8M-parameter model. Both ends condition on text the subscriber has already reconstructed. The recipient recovers the exact original, including whitespace. With the weights fixed, the encoder measured 566,363 candidate bytes when it joined the inserts and 516,263 when it conditioned each insert on the preceding reconstructed text. [Candidate lengths](weather/evidence/updates/candidate-sizes.json)

| What the subscriber receives | Comparison | Weather-trained model |
|---|---:|---:|
| 180 independent forecasts, installed | Stock TinyQwen 590,780 B · weather-primed PPMd 198,483 B | 203,593 B |
| 950 successive updates, installed | Strongest conventional method 552,881 B · matched stock model 552,881 B | **515,167 B** |
| One installation, 60 initial forecasts and all 950 updates | Previous-forecast PPMd **874,396 B** | 3,424,228 B · smaller receiver 2,518,145 B |
| Story-domain loss, nats per token | Stock 1.3990 | 4.7138 |

On the update stream the model saved 37,714 bytes (6.82%) across 60 held-out offices. It reduced 918 updates, tied on 32 and improved every office total. The 95% paired office interval was 34,643.925–40,699 bytes saved. All 18 methods restored every one of the 1,010 forecasts exactly. At the observed traffic mix, the smaller learned receiver would recover its installation cost against every conventional method at 28,134 updates. We observed 950. [All methods and timings](weather/evidence/updates/results.json) · [Installation costs](weather/evidence/updates/observed-installation-frontier.json)

Native Halo 1.3.0 trained all weights for two epochs on 71,462 weather-only rows on an AMD Ryzen AI Max+ 395 CPU. We froze the evaluation before retrieving the December 3–5 forecasts. Three paired runs reproduced a 65.538% reduction against the stock model on independently transmitted bulletins. Weather-primed PPMd still used fewer bytes there, and language modeling on TinyStories regressed. [Protocol](weather/PROTOCOL.md) · [Independent forecasts](weather/evidence/direct/paired-summary.json) · [Retention](weather/evidence/cpu-training/story-domain.json)

On one Modal H100 node, all three repetitions reproduced every independently transmitted frame. Six host CPU workers encoded the forecasts. CUDA evaluated both language models on the 100 stories. Loss rose from 1.3990 to 4.7138 nats per token. [H100 proof](weather/evidence/reproduction/h100/eligible-hardware.json)

Retraining from the public downloads reproduced the released weights byte for byte on CPU. [Clean training run](weather/evidence/reproduction/public-download/native-training.json)

**Reproduce** in the public Halo 1.3.0 image. Download the pinned judge and run `bash judge.sh` on one H100 node. The manifest supplies a single command that downloads and verifies the judge. To repeat the same evaluation on CPU, set `HALO_WEATHER_STORY_DEVICE=cpu`. Both models and all weather data are open. [Public download receipts](weather/evidence/reproduction/public-download/cold-checkouts.json) · [Paired judge](https://huggingface.co/spaces/drew/halo-weather-compression/resolve/c3bb66c12596be9828b4fe8018c2568ee87b3e5f/commands/judge.sh) · [Manifest](submission.yaml) · [Weather checkpoint](https://huggingface.co/drew/halo-weather-tinyqwen-1.8m) · [Complete dataset](https://huggingface.co/datasets/drew/halo-nws-forecast-revisions) · [Research writeup](https://huggingface.co/spaces/drew/halo-weather-compression)

## Acknowledgment

- Rules read and accepted by: @drewstone, 2026-12-01
