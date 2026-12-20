"""Reproducible local benchmark, identical prompt and fresh history per run."""
import argparse, json, statistics, time
from pathlib import Path
import free

def run_benchmark(model,q,modes,out,repeat=1,model_only=False):
    if not q.strip():raise ValueError('Prompt vide')
    results=[]
    for mode in modes:
        for i in range(repeat):
            calls=[]
            def measured(*args):
                return free.chat(*args,metrics=calls)
            print(f'\n=== {mode.upper()} {i+1}/{repeat} ===')
            started=time.perf_counter()
            trace={}
            answer,ok=free.solve(model,q,[],free.PROFILES[mode][0],False,call=measured,mode=mode,use_expert=not model_only,trace=trace)
            row={'mode':mode,'run':i+1,'seconds':round(time.perf_counter()-started,3),
                 'complete_and_heuristics_passed':ok,'heuristic_issues':free.issues(q,answer),
                 'calls':calls,'answer':answer,'route_details':trace}
            results.append(row)
            print(answer);print('Total:',row['seconds'],'s')
    report={'model':model,'prompt':q,'model_only':model_only,'results':results,
            'median_seconds':{m:statistics.median(r['seconds'] for r in results if r['mode']==m) for m in modes},
            'note':'Heuristic checks are not a factual accuracy score. Cached prompt and runner state can affect timings.'}
    # UTF-8 BOM lets Windows PowerShell 5.1 read accents by default.
    Path(out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8-sig')
    print('Resultats :',Path(out).resolve())
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='lfm3-turbo-v5')
    p.add_argument('--prompt-file',default=str(free.ROOT/'prompt.txt'))
    p.add_argument('--mode',choices=['turbo','boost','free','all'],default='turbo')
    p.add_argument('--repeat',type=int,choices=range(1,6),default=1)
    p.add_argument('--model-only',action='store_true',help='No automatic expert workflows; knowledge remains')
    a=p.parse_args()
    modes=list(free.PROFILES) if a.mode=='all' else [a.mode]
    run_benchmark(a.model,Path(a.prompt_file).read_text(encoding='utf-8-sig'),modes,free.ROOT/'benchmark-results.json',a.repeat,model_only=a.model_only)

if __name__=='__main__':main()
