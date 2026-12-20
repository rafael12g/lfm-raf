"""LFM-RAF local orchestration package."""
__version__ = "0.20.0"


def main():
    """Run the legacy console with its sibling modules and bundled data."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    if not (root / "training/moe/network.int8.onnx").is_file():
        env["LFM_RAF_SOURCE_ONLY"] = "1"
    return subprocess.call([sys.executable, str(root / "free.py"), *sys.argv[1:]], env=env)
