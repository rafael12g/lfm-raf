"""Check order, answer keys and logits-derived scores before tabulating results."""
from collections import Counter
import json
from pathlib import Path
import random
from questions import CASES


def read(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))


def check(data):
    rng = random.Random(44)
    hits = Counter()
    for (q, right, a, b, c, domain), row in zip(CASES, data["rows"], strict=True):
        options = [right, a, b, c]
        rng.shuffle(options)
        key = "ABCD"[options.index(right)]
        p = row["probabilities"]
        assert len(p) == 4 and min(p) >= 0 and abs(sum(p)-1) < 1e-5
        pred = "ABCD"[p.index(max(p))]
        assert (q, domain, key, pred, key == pred) == tuple(
            row[k] for k in ("question", "domain", "answer", "pred", "correct"))
        hits[domain] += int(key == pred)
    assert hits.total() == data["correct"] and len(CASES) == data["count"]
    return hits


if __name__ == "__main__":
    lfm = read("lfm3.json")
    for name, result in [
        ("Stock", lfm["baseline"]), ("V21", lfm["candidate"]),
        ("Qwen3", read("Qwen3-0.6B.json")),
        ("SmolLM2", read("SmolLM2-360M-Instruct.json")),
    ]:
        hits = check(result)
        print(name, dict(hits), hits.total(), "/", len(CASES))
