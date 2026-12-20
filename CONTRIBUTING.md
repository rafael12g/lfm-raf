# Contributing

Use Python 3.10+ and an isolated environment. The source runtime uses the standard library.
Run `LFM_RAF_SOURCE_ONLY=1 python free.py --self-test` and
`python benchmarks/report.py` before submitting a PR. On PowerShell set
`$env:LFM_RAF_SOURCE_ONLY="1"` first.

Include exact model tag, quantization, runtime, hardware and context length for performance claims.
Keep training, validation and test examples separate. Include raw results and describe any failed tests.
Do not commit checkpoints, credentials, private prompts, or personally identifiable infrastructure data.
For dependencies and pretrained weights, preserve upstream attribution and licensing.
