"""Reproduce the deployed selection policy on independent held-out questions.
No Ollama required. The timings are routing latency, not LLM tokens/s."""
import json,os,time,statistics
from pathlib import Path
import quality,moe_router,encoder_router
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training/moe'
def main():
    report=json.loads((OUT/'eval_report.json').read_text(encoding='utf-8'))
    state=moe_router.status()
    print('HELIOS:',state)
    if state!='actif (CPU, top-1)' and state!='non retenu par la calibration':return 2
    if encoder_router.status()!='actif (CPU int8)':return 2
    # Warm individual CPU branches separately; do not time model loading as warm inference.
    if state=='actif (CPU, top-1)':
        for g in moe_router.config()[0]['groups']:
            if moe_router.session(g) is None:return 2
    results={}
    old=os.environ.get('HELIOS_DISABLE_MOE')
    try:
        for name in ('test','field','fresh','blind'):
            rows=report[name]['helios']['cases'];out=[]
            for r in rows:
                q,y=r['prompt'],r['expected'];pred={}
                for mode in ('orion','helios'):
                    os.environ['HELIOS_DISABLE_MOE']='1' if mode=='orion' else '0'
                    quality._retrieval_plan.cache_clear()
                    t=time.perf_counter();cards,src=quality.retrieval_plan(q);ms=(time.perf_counter()-t)*1000
                    ids=[c['id'] for c in cards]
                    correct=(not ids if y=='other' else y in ids)
                    wrong=bool(ids and not correct)
                    pred[mode]=dict(selected=ids,source=src,ms=ms,correct=correct,wrong=wrong)
                out.append(dict(prompt=q,expected=y,**pred))
            summary={}
            for mode in ('orion','helios'):
                ms=[x[mode]['ms'] for x in out if x[mode]['source'] not in ('lexical','learned-fallback')]
                summary[mode]=dict(correct=sum(x[mode]['correct'] for x in out),wrong=sum(x[mode]['wrong'] for x in out),count=len(out),median_fallback_ms=statistics.median(ms) if ms else None,expert_branches=sum(x[mode]['source'].startswith('moe') for x in out))
            results[name]=dict(summary=summary,rows=out);print(name,summary)
    finally:
        if old is None:os.environ.pop('HELIOS_DISABLE_MOE',None)
        else:os.environ['HELIOS_DISABLE_MOE']=old
    (ROOT/'moe-benchmark-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8-sig')
    return 0
if __name__=='__main__':raise SystemExit(main())
