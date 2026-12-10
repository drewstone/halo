# Lossless delivery of weather forecast revisions

Track `ft-hf` · Model `MehTheHedgehog/TinyQwen3-1.8M-Base`

The sender and receiver use the same fixed-point language model to compress a National Weather Service forecast and recover its original bytes. A second experiment gives both endpoints the previous forecast from the same office. Both experiments charge the bytes needed to send updates and measure how much a new receiver must install.

Study design and comparators are registered in [the protocol](weather/PROTOCOL.md). Results and the public branch will be filled in after evaluation.

## Acknowledgment

- Rules read and accepted by: @drewstone, 2026-12-01
