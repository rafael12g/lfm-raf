<div align="center">

# LFM-RAF
### HELIOS · Local intelligence, lightweight orchestration

A practical local AI assistant for infrastructure, code and everyday reasoning.
Built around Ollama, deterministic tools and specialized retrieval.

[![Source tests](https://github.com/rafael12g/lfm-raf/actions/workflows/test.yml/badge.svg)](https://github.com/rafael12g/lfm-raf/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/rafael12g/lfm-raf)](https://github.com/rafael12g/lfm-raf/releases)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://python.org)
[![Runtime](https://img.shields.io/badge/Runtime-Ollama-222222)](https://ollama.com)

[Install](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Research](#research-track) · [Guide français](guides/helios-fr.md)

</div>

## Why LFM-RAF?

- **Fast local inference** — three profiles (Turbo, Boost, Free), with bounded generation and targeted retries.
- **Reliable tools** — deterministic IPv4, VLSM and arithmetic workflows.
- **Technical knowledge** — local reference cards for networking, Windows/AD, Linux, Docker and more.
- **Sparse auxiliary MoE** — optional CPU experts select relevant knowledge without changing the Ollama decoder.
- **Reproducible research** — training code, raw evaluations and an experimental decoder fine-tune.

The current stable runtime is HELIOS V20. The repository provides the source edition, which uses the lightweight router by default when optional assets are absent. The trained ONNX files, tokenizer and prototypes are separate artifacts. No LFM3 generation weights ship with these packages.

## Quick start

Requirements: Python 3.10+, Ollama running locally, and an installed model. Choose a tag available on your machine with `ollama list`.

### Windows / Linux

```bash
git clone https://github.com/rafael12g/lfm-raf.git
cd lfm-raf
ollama pull lfm3:1.7b-qad-q4_0
python free.py --no-deep-router --model lfm3:1.7b-qad-q4_0
```

On Windows use `py -3` in place of `python` if needed. The portable ZIP includes `Start-LFM-RAF.cmd`. The tag above was used in development; if it is unavailable in your Ollama registry, use any installed compatible chat model.

### Python wheel

Download the wheel from [Releases](https://github.com/rafael12g/lfm-raf/releases).

```bash
python -m pip install lfm_raf-0.20.0-py3-none-any.whl
lfm-raf --no-deep-router --model lfm3:1.7b-qad-q4_0
```

You can also install from a source checkout with `python -m pip install .`.

### Container

Download the optional Docker archive from the release and load it with `docker load -i LFM-RAF-0.20.0-docker-amd64.tar.gz` (Linux amd64 image), or build locally. Build the wheel first with `python -m pip wheel --no-deps . -w dist`, then build and run:

```bash
docker build -t lfm-raf:0.20.0 .
docker run --rm -it --add-host=host.docker.internal:host-gateway lfm-raf:0.20.0
```

The container runs the source application. Ollama runs separately. The host must allow access from the container; do not expose an unauthenticated Ollama server to the Internet. Override `OLLAMA_HOST` for another trusted endpoint.

## Console

| Command | Function |
|---|---|
| `/turbo` | Low-latency profile |
| `/boost` | Extended reasoning/correction budget |
| `/free` | Direct generation profile |
| `/vlsm 192.168.10.0/24 100 50 25 10` | Deterministic subnet allocation |
| `/ip 192.168.10.45/24` | IPv4 network details |
| `/calc 12*7` | Arithmetic |
| `/benchmark`, `/suite` | Local tests and JSON reports |
| `/router`, `/sources`, `/reset`, `/quit` | Inspect, reset or exit |

Use `--show-thinking` to display model reasoning when available, and `--model-only` to disable automatic expert workflows. Outputs can still contain mistakes.

## Architecture

```mermaid
flowchart TD
    Q[User prompt] --> D{Deterministic tool?}
    D -->|Yes| T[IPv4 / math / other tools]
    D -->|No| R[Lexical / learned router]
    R --> M[Optional top-1 CPU expert]
    M --> K[Relevant local knowledge]
    R --> K
    K --> L[Ollama model]
    L --> V[Response checks and bounded retry]
    V --> A[Answer]
    T --> A
```

| HELIOS routing configuration | Parameters |
|---|---:|
| Adjustable across four experts | 141,840,484 |
| Adjustable per selected expert | 35,460,121 |
| Changed values in training | 141,838,406 |

These are auxiliary routing parameters. Each expert is initialized from DistilCamemBERT. The sparse router selects a branch for uncertain prompts; the source edition falls back to lightweight retrieval. See [training](training/README.md) and [French technical notes](guides/helios-fr.md).

## Benchmarks

### Cross-model pilot · 24 identical questions

Measured using BF16 inference on CPU, model-specific chat templates, the same shuffled choices (seed 44), and constrained next-token A/B/C/D selection with thinking disabled where supported. This evaluates choice discrimination and does not measure free-form reasoning, throughput or instruction adherence.

| Model | Correct | Accuracy | |
|---|---:|---:|---|
| LFM3 1.7B stock | 16/24 | 66.7% | █████████████░░░░░░░ |
| LFM-RAF V21 experimental | 16/24 | 66.7% | █████████████░░░░░░░ |
| Qwen3 0.6B | 11/24 | 45.8% | █████████░░░░░░░░░░░ |
| SmolLM2 360M Instruct | 7/24 | 29.2% | ██████░░░░░░░░░░░░░░ |

| Domain | Stock | V21 | Qwen3 | SmolLM2 |
|---|---:|---:|---:|---:|
| Science (4) | 4 | 4 | 3 | 1 |
| Knowledge (4) | 3 | 3 | 1 | 0 |
| Math (4) | 0 | 0 | 2 | 4 |
| Logic (3) | 0 | 0 | 0 | 1 |
| Reading (1) | 1 | 1 | 1 | 0 |
| Code (4) | 4 | 4 | 2 | 1 |
| Language (4) | 4 | 4 | 2 | 0 |

All 24 V21 predictions match the stock model. Math and logic remain major weaknesses. This small project-authored pilot does not establish superiority to larger models, and no Qwen 4B/8B or GPT-OSS 20B comparison has yet been measured.

[Raw data, exact revisions and reproduction](benchmarks/README.md)

### Application retrieval · 126 project-specific prompts

| Router | Relevant retrievals | Wrong retrievals |
|---|---:|---:|
| ORION V18 | 84/126 (66.7%) | 6 |
| HELIOS V20 | 99/126 (78.6%) | 7 |

**+11.9 percentage points** in retrieval accuracy on this internal suite. The suite measures knowledge routing, not end-to-end LLM accuracy. Full results are in [training/moe/eval_report.json](training/moe/eval_report.json).

### Measure on your own GPU

```bash
python benchmarks/ollama_compare.py --models lfm3:1.7b-qad-q4_0 qwen3:0.6b
```

Install the chosen tags before running. The script records exact-letter success, individual responses, load time and median generation tokens/s. Short letter responses are a weak throughput test; use `benchmark.py` with longer prompts to assess sustained generation. No new GPU speed or VRAM claims are made here.

## Research track

[V21 experimental training](experiments/v21) updates 307,374,592 existing decoder scalars (last five layers); total model size remains 1,728,801,536. The first pilot used 40 training examples and showed no improvement on the choice test. V21 stays experimental while training data and evaluations improve.

Long-term goals: stronger instruction following, math and reasoning, blinded larger-model comparisons, validated GPU throughput and reproducible model artifacts.

## Development

```bash
LFM_RAF_SOURCE_ONLY=1 python free.py --self-test
python benchmarks/report.py
python -m pip wheel --no-deps . -w dist
python packaging/build_portable.py
```

PowerShell: set `$env:LFM_RAF_SOURCE_ONLY="1"` before the self-test. Source tests omit only the checks requiring separately distributed ONNX assets.

See [changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md), and [security](SECURITY.md).

## Attribution and availability

Independent project by Rafael Galaup. Built on [Liquid AI LFM](https://huggingface.co/LiquidAI), [Ollama](https://ollama.com) and [cmarkea/distilcamembert-base](https://huggingface.co/cmarkea/distilcamembert-base). Upstream terms and notices remain applicable. See [base model notice](training/BASE_MODEL_NOTICE.md) and [V21 upstream license](experiments/v21/UPSTREAM-LICENSE.txt). A separate project-wide license has not yet been selected.
