# LFM-RAF V21 — experimental direct generative SFT

Unlike HELIOS V20's auxiliary router, this experiment updates existing LFM3 decoder weights. The architecture and total parameter count (1,728,801,536) remain unchanged. The model was loaded from LiquidAI/LFM3-1.7B revision f72dfe953f534820b0cbbbff63b003fd2d43ced5; see upstream LICENSE and attribution. This is a separate experimental fine-tune, not an official Liquid AI release.

The last five decoder layers contain 307,374,592 adjustable scalars; 54 parameter tensors are selected. Trainable tensors use FP32, other tensors BF16, CPU autocast, Adafactor optimizer. An eager no-cache single-sequence path is used because the pinned upstream code references integration helpers missing in the installed Transformers build. Only short unpadded sequences (<=192 tokens) are supported in this training code. This does not change the deployment architecture.

The original seed corpus includes mathematical operations, code, logical reasoning, simple instructions, and some bilingual factual examples. It is not a representative general intelligence corpus. The pilot only uses 40 examples and a small held-out subset, not all available data. The separate 24 multiple-choice questions test constrained next-token discrimination, not free-response generation.

## Reproduce

Python 3.12; install PyTorch 2.8 CPU, Transformers 5.12.1, safetensors, NumPy:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.12.1 safetensors numpy
hf download LiquidAI/LFM3-1.7B --revision f72dfe953f534820b0cbbbff63b003fd2d43ced5 --local-dir lfm-base
python make_corpus.py
python train_generative.py --base lfm-base --output run --steps 40 --eval-count 8 --threads 6 --max-length 192 --lr 0.00005
python eval_choices.py --base lfm-base --checkpoint run/partial-finetuned.safetensors --output run/choices.json
```

The pinned model uses custom Python code. Inspect the upstream local files before running. The trainer enables trust_remote_code only on the supplied local directory; no network model download happens inside the training script. This workflow assumes ~9 GB free RAM and multiple GB of disk; CUDA training and GGUF conversion are not verified. Do not select or tune a checkpoint using the test scores.

## Apply a checkpoint (optional, experimental only)

The distributed delta is lossless relative to the exact original BF16 weight file. It is not a GGUF nor a LoRA adapter.
```bash
python delta_checkpoint.py unpack --base lfm-base/model.safetensors --input delta.npz --output partial-finetuned.safetensors --metadata delta.json
python merge_checkpoint.py --base lfm-base --checkpoint partial-finetuned.safetensors --report report.json --output lfm-raf-v21-hf
```
This produces a separate HF model directory; it cannot overwrite the base. Both checkpoint and base hashes are checked. Convert and quantize with a llama.cpp version supporting LFM3, then compare identical sampling settings with the original on the target GTX 1660 Ti before deployment. No verified Ollama/GPU throughput claim; do not overwrite the working V20 deployment.

Report files explicitly separate FP32 changed values, BF16 changed values, token metrics, and constrained-choice results. No claim to outperform Qwen or GPT-OSS on general tasks.

## Pilot results (measured)

- 307,374,592 parameters selected; 307,349,011 distinct FP32 values changed; all 54 selected tensors received nonzero gradients.
- 37,012,617 distinct stored BF16 values differ from the original due to rounding. The original FP32 master weights were not retained.
- 40 optimizer updates on 40 distinct examples, 154.7 seconds through the last update, 180.36 seconds including subsequent evaluation (CPU).
- Eight teacher-forced held-out test prompts: 25/37 correct tokens before vs 30/37 after (67.57% vs 81.08%); loss 2.3681 vs 1.8740. Eight validation prompts: 24/40 vs 28/40, loss 2.8550 vs 2.0942. These before/after scores use FP32 trainable weights with BF16 autocast.
- Independent 24-question constrained-choice test on original vs stored BF16 candidate: 16/24 vs 16/24, with identical predicted letters. Mean negative log probability of correct choice 1.3444 vs 1.3219.
- Lossless compressed delta reconstruction was tested against the exact SHA-256 of the BF16 checkpoint. The resulting checkpoint is not a verified GGUF or Ollama model.

**Decision:** experimental only; no proven general-purpose improvement. Keep HELIOS V20 as the stable runtime and compare larger independently sourced instruction data and a much larger blind benchmark before selecting a successor.
