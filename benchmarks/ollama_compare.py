"""Run identical prompts on installed Ollama models. Saves raw responses and timing."""
import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path
from questions import CASES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--output", type=Path, default=Path("ollama-comparison.json"))
    a = p.parse_args()
    rng = random.Random(44)
    prompts = []
    for q, correct, x, y, z, domain in CASES:
        choices = [correct, x, y, z]
        rng.shuffle(choices)
        prompts.append((q+"\n"+"\n".join(f"{k}. {v}" for k,v in zip("ABCD", choices))+"\nAnswer with the letter only.", "ABCD"[choices.index(correct)], domain))
    results = []
    for model in a.models:
        rows = []
        for prompt, expected, domain in prompts:
            body = {"model": model, "messages": [{"role":"user","content":prompt}],
                    "stream":False,"think":False,"options":{"temperature":0,"seed":44,"num_ctx":2048,"num_predict":64}}
            start = time.perf_counter()
            req = urllib.request.Request(a.host.rstrip("/")+"/api/chat",
                    data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=300) as response:
                r = json.load(response)
            content = r["message"]["content"].strip()
            duration = r.get("eval_duration",0)
            rows.append({"prompt":prompt,"expected":expected,"domain":domain,"response":content,
                "correct":content==expected,"seconds":time.perf_counter()-start,
                "generation_tps":r.get("eval_count",0)*1e9/duration if duration else None,
                "prompt_tokens":r.get("prompt_eval_count"),"load_ns":r.get("load_duration")})
        rates = [x["generation_tps"] for x in rows if x["generation_tps"] is not None]
        result = {"model":model,"correct":sum(x["correct"] for x in rows),"count":len(rows),
                  "median_generation_tps":statistics.median(rates) if rates else None,
                  "rows":rows}
        results.append(result)
        print(model,result["correct"],"/",result["count"],"median t/s",result["median_generation_tps"])
        a.output.write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__ == "__main__":
    main()
