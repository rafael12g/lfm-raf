"""Comparable V18/V20 local Ollama benchmark. Requires the extracted V18 folder.
No training, no downloads, no automatic execution of output. Save raw answers.
"""
import argparse, importlib, json, statistics, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROMPTS=[
 ("ad-join","Après changement de VLAN, Windows ne rejoint plus le domaine Active Directory. Le contrôleur répond au ping. Donne trois causes, cinq commandes de diagnostic, interprétation, SRV/Kerberos, correction minimale. 400 mots maximum."),
 ("vlsm-code","Écris un script Python utilisant uniquement la bibliothèque standard qui prend un réseau IPv4 en CIDR et des besoins en hôtes, calcule les sous-réseaux VLSM, masques, plages et broadcasts. Teste avec 10.77.4.0/24 et 60, 30, 12, 4 machines."),
 ("docker","En deux phrases, explique pourquoi EXPOSE 8080 dans un Dockerfile ne suffit pas pour publier le port sur l'hôte."),
 ("raid","Pourquoi un RAID 1 ne protège-t-il pas contre une suppression accidentelle ? Donne deux phrases."),
 ("ssh","Le serveur Linux répond au ping mais SSH expire. Donne trois vérifications en lecture seule, sans inventer d'adresse."),
 ("logic","Explique en deux phrases la différence entre une condition nécessaire et une condition suffisante."),
]
def worker(folder,model,prompt,budget):
    sys.path.insert(0,str(folder));f=importlib.import_module('free')
    calls=[]
    def call(m,msg,think,b,show):
        return f.chat(m,msg,think,b,False,metrics=calls)
    trace={};t=time.perf_counter()
    answer,passed=f.solve(model,prompt,[],budget,False,call=call,trace=trace)
    result={'seconds':time.perf_counter()-t,'answer':answer,'checks_passed':passed,'trace':trace,'calls':calls}
    print('ASTRA_RESULT:'+json.dumps(result,ensure_ascii=True))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--v18',type=Path);p.add_argument('--model',default='lfm3-turbo-v5')
    p.add_argument('--budget',type=int,default=1024);p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--worker',type=Path);p.add_argument('--prompt')
    a=p.parse_args()
    if a.worker:worker(a.worker.resolve(),a.model,a.prompt,a.budget);return
    if not a.v18 or not (a.v18/'free.py').is_file():p.error('--v18 doit pointer vers le dossier FREE-ORION extrait')
    if not 128<=a.budget<=4096 or not 1<=a.repeat<=5:p.error('budget 128..4096, repeat 1..5')
    rows=[]
    for round in range(a.repeat):
        for case,q in PROMPTS:
            for name,folder in ([('v18',a.v18),('v20',ROOT)] if round%2==0 else [('v20',ROOT),('v18',a.v18)]):
                print(round+1,case,name,flush=True)
                ret=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(folder.resolve()),'--model',a.model,'--prompt',q,'--budget',str(a.budget)],capture_output=True,text=True,encoding='utf-8',errors='replace',env={**__import__('os').environ,'PYTHONIOENCODING':'utf-8'})
                lines=[x for x in ret.stdout.splitlines() if x.startswith('ASTRA_RESULT:')]
                if ret.returncode or not lines:raise RuntimeError(ret.stderr or ret.stdout)
                rows.append(dict(case=case,version=name,round=round,prompt=q,**json.loads(lines[-1].split(':',1)[1])))
                (ROOT/'comparison-results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8-sig')
    for v in ('v18','v20'):
        r=[x for x in rows if x['version']==v];calls=[c for x in r for c in x['calls'] if c.get('generation_tps') is not None]
        gen=statistics.median(c['generation_tps'] for c in calls) if calls else None
        print(v,'median seconds',round(statistics.median(x['seconds'] for x in r),3),'median generation t/s',gen,'experts',sum(x['trace']['expert_used'] for x in r),'checks passed',sum(x['checks_passed'] for x in r),'/',len(r))
    print('Les contrôles ne sont pas un score de vérité. Lire les réponses et distinguer experts et génération.')
if __name__=='__main__':main()
