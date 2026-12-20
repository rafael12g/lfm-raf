"""Re-run the routing test on the current machine, no Ollama required."""
import json, os, statistics, time
from pathlib import Path
import encoder_router, quality,router

ROOT=Path(__file__).resolve().parent
def main():
    os.environ['HELIOS_DISABLE_MOE']='1'
    report=json.loads((ROOT/'training/encoder/eval_report.json').read_text(encoding='utf-8'))
    rows=report['test']['orion']['cases']
    state=encoder_router.status()
    print('Encodeur:',state)
    if state!='actif (CPU int8)':
        print('Le moteur NOVA reste disponible. Installer onnxruntime et tokenizers pour le test ORION.')
        return 2
    result=[]
    timing=[]
    for row in rows:
        q,y=row['prompt'],row['expected']
        lex=[c['id'] for c in quality.lexical_retrieve(q)]
        lin=lex or ([r] if (r:=router.fallback(q)) else [])
        start=time.perf_counter()
        got,route=quality.retrieval_plan(q)
        elapsed=(time.perf_counter()-start)*1000
        if not lex:timing.append(elapsed)
        ids=[c['id'] for c in got]
        def good(x):return not x if y=='other' else y in x
        result.append(dict(prompt=q,expected=y,lexical=lex,nova=lin,orion=ids,route=route,orion_ms=elapsed,lexical_correct=good(lex),nova_correct=good(lin),orion_correct=good(ids)))
    summary=dict(cases=len(result),lexical=sum(r['lexical_correct'] for r in result),nova=sum(r['nova_correct'] for r in result),orion=sum(r['orion_correct'] for r in result),median_fallback_ms=statistics.median(timing) if timing else None)
    out=ROOT/'router-benchmark-results.json'
    out.write_text(json.dumps({'summary':summary,'results':result},ensure_ascii=False,indent=2),encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('Rapport:',out)
    return 0
if __name__=='__main__':raise SystemExit(main())
