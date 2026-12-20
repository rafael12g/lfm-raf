"""Offline measurements: expert routing, verified results, context size.
No claims about LLM output quality or GPU throughput."""
import json, statistics,time
from pathlib import Path
import astra, free, quality, contracts
ROOT=Path(__file__).resolve().parent
Q=[
("ad1","Depuis son passage dans un nouveau VLAN, le PC Windows ne parvient pas à joindre Active Directory. Diagnostic en cinq commandes avec causes, SRV et Kerberos.","expert-ad-join"),
("ad2","Pourquoi la jonction au domaine Windows avec contrôleur de domaine échoue après déplacement de sous-réseau ? Donne les commandes de diagnostic.","expert-ad-join"),
("vlsm1","Crée un script Python avec ipaddress pour calculer automatiquement VLSM à partir de besoins en hôtes. Teste 172.16.0.0/24 et 62, 18, 12 machines.","expert-vlsm-code"),
("vlsm2","Écris une fonction Python VLSM avec la bibliothèque standard prenant un réseau et les nombres d'hôtes.","expert-vlsm-code"),
("mixed","Un poste Windows ne rejoint plus son domaine Active Directory après changement de VLAN.\n1. Diagnostic avec causes.\n2. Écris une fonction Python is_ipv4(s) utilisant la bibliothèque standard qui rejette les IPv6.","expert-ad-ipv4"),
("not_ad","Explique simplement les enregistrements SRV de Active Directory.","none"),
("not_py","Écris un script Python VLSM sans ipaddress, avec des classes et export JSON.","none"),
("not_count","Windows ne peut rejoindre Active Directory après changement de VLAN. Diagnostic : trois commandes.","none"),
]
def main():
    rows=[]
    for id,q,expected in Q:
        t=time.perf_counter();r=astra.composable(q);ms=(time.perf_counter()-t)*1000
        actual=r[1] if r else 'none'
        rows.append(dict(id=id,prompt=q,expected=expected,actual=actual,correct=actual==expected,ms=ms,response=r[0] if r else None))
    saved=json.loads((ROOT/'training/encoder/eval_report.json').read_text())
    sizes=[]
    for row in saved['test']['orion']['cases']:
        q=row['prompt'];cards=quality.retrieve(q)
        old=quality.evidence(q);new=astra.compact_notes(q,cards)
        if old:sizes.append(dict(prompt=q,old_chars=len(old),new_chars=len(new),old_cards=[c['id'] for c in cards]))
    report={'expert_cases':rows,'expert_passed':sum(r['correct'] for r in rows),'expert_count':len(rows),'context_cases':len(sizes),'old_context_chars':sum(r['old_chars'] for r in sizes),'new_context_chars':sum(r['new_chars'] for r in sizes),'context_detail':sizes,
    'notes':'Character count, not measured GPU tokens/s. Expert cases authored for regression checking, not independent LLM intelligence benchmark.'}
    (ROOT/'training/astra-benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k not in ('expert_cases','context_detail')})
    if report['expert_passed']!=len(rows):raise SystemExit(1)
if __name__=='__main__':main()
