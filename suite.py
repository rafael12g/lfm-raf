"""Screening suite: reference patterns / constraints, NOT a factual grader.
Runs local Ollama only; command output is never executed."""
import argparse, json, os, re, statistics, time
from pathlib import Path
import free
import contracts

def grade(case,answer):
    checks=[{'name':name,'passed':bool(re.search(pattern,answer,re.I|re.M))} for name,pattern in case['criteria']]
    checks +=[{'name':name,'passed':not bool(re.search(pattern,answer,re.I|re.M))} for name,pattern in case.get('forbidden',[])]
    if 'exact' in case:checks.append({'name':'Texte exact','passed':answer.strip()==case['exact']})
    return checks

def functional(case,answer):
    # Functional cases are deliberately not mixed with keyword scores.
    checks=[]
    if contracts.ipv4_task(case['prompt']):
        checks += [vars(x) for x in contracts.ipv4_checks(answer)]
    if 'exact' in case:
        checks.append({'name':'Sortie exacte','passed':answer.rstrip('\n')==case['exact'],'detail':'Comparaison de la réponse complète'})
    for issue in free.issues(case['prompt'],answer):
        checks.append({'name':'Contrat ciblé','passed':False,'detail':issue})
    return checks

def run_suite(model,out,model_only=False,case_file=None,raw=False):
    cases=json.loads(Path(case_file or free.ROOT/'suite.json').read_text(encoding='utf-8'))
    results=[]
    for case in cases:
        calls=[];trace={}
        def measured(*args):
            return free.chat(*args,metrics=calls)
        print(f"\n=== {case['id']} : {case['topic']} ===")
        started=time.perf_counter()
        try:
            answer,ok=free.solve(model,case['prompt'],[],free.PROFILES['free' if raw else 'turbo'][0],False,call=measured,mode='free' if raw else 'turbo',use_expert=not (model_only or raw),trace=trace)
            error=None
        except (ValueError,RuntimeError,OSError) as exc:
            answer='';ok=False;error=str(exc)
        checks=grade(case,answer)
        contracts_checked=functional(case,answer)
        passed=bool(ok and not error and all(c['passed'] for c in checks+contracts_checked))
        elapsed=round(time.perf_counter()-started,3)
        row={'id':case['id'],'topic':case['topic'],'prompt':case['prompt'],'route_details':trace,'seconds':elapsed,'calls':calls,'answer':answer,'checks':checks,'functional_checks':contracts_checked,'case_passed':passed,'response_complete_and_heuristics_passed':ok,'error':error}
        results.append(row)
        print(answer);print(f"Critères textuels : {sum(c['passed'] for c in checks)}/{len(checks)} | contrat : {'OK' if passed else 'NON VALIDÉ'} | {elapsed:.2f} s | route {trace.get('route')}")
        for c in contracts_checked:
            if not c['passed']:print(f"  - {c['name']}: {c.get('detail','')}")
    totals={}
    for group,subset in [('application',results),('llm',[r for r in results if not r['route_details'].get('expert_used')]),('experts',[r for r in results if r['route_details'].get('expert_used')])]:
        all_checks=[c for r in subset for c in r['checks']]
        totals[group]={'cases':len(subset),'cases_passed':sum(r['case_passed'] for r in subset),'functional_cases':sum(bool(r['functional_checks']) for r in subset),'criteria_passed':sum(c['passed'] for c in all_checks),'criteria_total':len(all_checks),'median_seconds':statistics.median(r['seconds'] for r in subset) if subset else None}
    report={'model':model,'mode':'free' if raw else 'turbo','model_only':model_only,'raw':raw,'learned_router':os.getenv('NOVA_DISABLE_ROUTER')!='1' and not raw,'deep_router_requested':os.getenv('ORION_DISABLE_ENCODER')!='1' and os.getenv('NOVA_DISABLE_ROUTER')!='1' and not raw,'results':results,'summary':totals,'note':'Critères textuels conservés pour historique. Cas validés = fin complète + critères + contrats ciblés, pas une preuve de vérité générale. Tests IPv4 interprétés dans un AST restreint. Expertise et modèle distingués.'}
    Path(out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8-sig')
    print('\nRésumé :',json.dumps(totals,ensure_ascii=False));print('Rapport :',Path(out).resolve())
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='lfm3-turbo-v5')
    p.add_argument('--model-only',action='store_true')
    p.add_argument('--raw',action='store_true',help='Réponse brute sans notes ni reprises, avec évaluation identique')
    p.add_argument('--output',default=str(free.ROOT/'suite-results.json'))
    p.add_argument('--no-learned-router',action='store_true')
    p.add_argument('--no-deep-router',action='store_true')
    p.add_argument('--no-moe',action='store_true')
    a=p.parse_args()
    if a.no_learned_router: os.environ['NOVA_DISABLE_ROUTER']='1'
    if a.no_moe:os.environ['HELIOS_DISABLE_MOE']='1'
    if a.no_deep_router: os.environ['ORION_DISABLE_ENCODER']='1'
    run_suite(a.model,Path(a.output),model_only=a.model_only,raw=a.raw)
