# Changelog

## 0.20.0 — HELIOS / source distribution

- Four trained auxiliary routing experts, sparse top-1 selection.
- Deterministic networking and calculation tools, local knowledge, response validation.
- Portable source archive and installable Python wheel.
- Cross-model comparison reports and an Ollama comparison runner.
- Configurable Ollama host, automated source smoke tests and packaging.

## Research track — V21

A direct fine-tuning experiment updates 307,374,592 existing decoder scalars.
The 24-question choice test is tied with stock LFM3. Experimental training is
documented in [experiments/v21](experiments/v21); it is not promoted to the default runtime.
