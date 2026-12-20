# Evaluation protocol

`questions.py` contains 24 bilingual questions; correct option placement is shuffled using Python random seed 44. The four answer letters are each one token for the evaluated tokenizers. The score selects the greatest next-token logit among the four letter tokens. The stored probabilities are normalized over those letters only. It is an internal, small convenience sample, with no claim of external benchmark equivalence.

Pinned model revisions:
- LiquidAI/LFM3-1.7B: f72dfe953f534820b0cbbbff63b003fd2d43ced5
- Qwen/Qwen3-0.6B: c1899de289a04d12100db370d81485cdf75e47ca
- HuggingFaceTB/SmolLM2-360M-Instruct: a10cc1512eabd3dde888204e902eca88bddb4951

CPU BF16, PyTorch 2.8 and Transformers 5.12.1. The LFM3 experiment uses its custom eager forward compatibility path, described in the V21 README. Raw results are in the JSON files next to this guide. Comparing model logits under their own tokenization and templates is not the same as comparing free-form generated answers.

```bash
python benchmarks/report.py
python -m pip install torch==2.8.0 transformers==5.12.1
python benchmarks/compare.py Qwen/Qwen3-0.6B
python benchmarks/compare.py HuggingFaceTB/SmolLM2-360M-Instruct
```

The V21 script is in `experiments/v21/eval_choices.py`. For installed Ollama models, `ollama_compare.py` instead measures exact generated letter responses and records raw metrics; these results must be reported separately from the constrained logit scores.
