# Release notes

## v0.1.0-alpha · 2026-12-17

Run Ora on your laptop. This first research preview includes an offline Apple Silicon runner for Ora 9B with automatic planning, action routing and five-step decoding. The converter checks the official FP8 input, quantizes language weights to 4 bits and keeps vision in BF16.

- Compare the original path, a final-layer optimization and experimental late visual-token removal.
- Recompute a separate adapted CPU student's 306 recorded timings using the laptop command.
- Inspect [the benchmark protocol](docs/benchmark.md) and [30-second film](assets/ora-lite.mp4).

The student checkpoint and recordings are excluded. Both timing series are historical. There was no physical robot trial in this release. Generalization remains open. In the separate A10G study, blue-cup median error rose from 14.38 mm on a familiar demonstration sampled at different times to 28.81 mm when the entire demonstration was withheld.
