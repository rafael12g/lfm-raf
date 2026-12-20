"""Build the portable source edition, excluding model binaries and caches."""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dst = root / "dist" / "LFM-RAF-0.20.0-portable.zip"
dst.parent.mkdir(exist_ok=True)
paths = [*root.glob("*.py"), *root.glob("*.cmd"), *root.glob("*.md"),
         *root.glob("*.json"), root/"prompt.txt", root/"pyproject.toml"]
for folder in ("docs", "guides", "training", "benchmarks", "experiments"):
    paths += [p for p in (root/folder).rglob("*")
              if p.is_file() and p.suffix in {".json", ".jsonl", ".py", ".md", ".txt", ".tsv"}]
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(paths)):
        z.write(p, "LFM-RAF/" + p.relative_to(root).as_posix())
print(dst)
