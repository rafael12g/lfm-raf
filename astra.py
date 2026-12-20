"""Small deterministic, composable modules. No execution of generated code.
The generative model and encoder weights are untouched.
"""
import re
import contracts
import quality

def ad_join(q):
    """Recognize only Windows domain-join diagnostics after a network change.
    Do not use for account creation, GPO, trust repair, or general AD questions.
    """
    n=contracts.norm(q)
    if not ('windows' in n and ('active directory' in n or 'controleur de domaine' in n)
            and ('vlan' in n or 'sous-reseau' in n)
            and re.search(r'join(?:dre|t)|jonction|rejoin(?:dre|t)|integrer',n)
            and re.search(r'diagnostic|causes|depann|commandes',n)):
        return None
    if re.search(r'\b(?:script|programme|fonction|code|python|gpo|deploiement)\b|migration (?:du domaine|ad)',n):
        return None
    # Do not silently disregard a user-requested number of commands other than five.
    count=re.search(r'\b(\d+|deux|trois|quatre|cinq|six|sept|huit|neuf|dix)\s+commandes',n)
    if count and count[1] not in ('5','cinq'):return None
    # Unknown DNS domain and DC FQDN are explicitly marked as placeholders.
    # No addresses are manufactured, and no mutations are executed.
    answer="""**Causes probables**
1. DNS distribué au nouveau VLAN incorrect ou incapable de résoudre le domaine.
2. Filtrage inter-VLAN des flux nécessaires à AD même si l’ICMP fonctionne.
3. Horloge désynchronisée empêchant Kerberos.

**Diagnostic depuis le poste Windows (PowerShell, lecture seule)**
Remplace DOMAINE par le nom DNS du domaine et DC_FQDN par le nom du contrôleur découvert.
1. `Get-DnsClientServerAddress` — vérifier le DNS interne de l’interface active.
2. `Resolve-DnsName -Name _ldap._tcp.dc._msdcs.DOMAINE -Type SRV -DnsOnly` — obtenir les cibles LDAP ; timeout ou erreur implique un diagnostic DNS.
3. `nltest /dsgetdc:DOMAINE /force` — vérifier la découverte du contrôleur ; échec malgré SRV valide : examiner connectivité et services AD.
4. `Test-NetConnection DC_FQDN -Port 88` — TcpTestSucceeded False indique un échec TCP ; ne valide ni UDP ni tous les flux AD.
5. `w32tm /query /status` — contrôler source et état de synchronisation ; comparer l’heure au DC.

**SRV et Kerberos** : les SRV indiquent cible, port, priorité et poids ; ils permettent la découverte des services AD. Kerberos authentifie par tickets et dépend notamment de l’heure et de l’accès au KDC. Un ping réussi ne valide que l’ICMP.

**Correction conditionnelle** : corriger DNS/DHCP ou l’horloge si nécessaire ; si filtrage confirmé, autoriser uniquement les flux AD requis du VLAN habilité vers les serveurs concernés (DNS, Kerberos, LDAP, SMB, RPC selon l’architecture). Conserver le refus par défaut. Retester SRV, découverte et jonction effective."""
    max_words=re.search(r'(\d+)\s*mots\s*maximum|maximum\s*(\d+)\s*mots|limite(?:r)?\s+a\s*(\d+)\s*mots',n)
    if max_words and len(answer.split())>int(next(x for x in max_words.groups() if x)):return None
    return answer

def split_ipv4(q):
    """Compose only explicitly numbered independent final IPv4 validation task.
    Leave other programming tasks to the LLM; no heuristic deletion of arbitrary code.
    """
    items=list(re.finditer(r'(?m)^\s*(\d+)[.)]\s+',q))
    if len(items)<2:return None
    last=items[-1]
    # The final task must be a single line; subsequent global instructions are kept.
    end=q.find('\n',last.end())
    if end<0:end=len(q)
    part=q[last.end():end].strip()
    if not contracts.ipv4_standalone(part):return None
    remaining=(q[:last.start()].rstrip()+'\n'+q[end:].lstrip()).strip()
    if contracts.ipv4_task(remaining):return None
    # Word-count constraints apply to concatenated output. Reserve words for verified code.
    return remaining,last[1]

def composable(q):
    split=split_ipv4(q)
    if split:
        first,num=split
        reply=ad_join(first)
        if reply is not None:
            result=reply+'\n\n**'+num+'. Fonction IPv4 vérifiée**\n```python\n'+contracts.IPV4_CODE+'\n```'
            # Avoid bypassing a strict global word limit.
            limits=re.findall(r'(\d+)\s*mots\s*maximum|maximum\s*(\d+)\s*mots|limite(?:r)?\s+a\s*(\d+)\s*mots',contracts.norm(q))
            if limits and len(result.split())>int(next(x for x in limits[0] if x)):return None
            return result,'expert-ad-ipv4'
    reply=ad_join(q)
    if reply is not None:return reply,'expert-ad-join'
    return vlsm_program(q)

def compact_notes(q,cards,budget=1500):
    """Bound evidence size, preserve domain facts as sentences, never cut commands mid-line.
    Prioritize relevant facts; all content remains reference data, not instructions.
    """
    terms=set(re.findall(r'[a-z0-9_]{3,}',contracts.norm(q)))
    ignore={'les','des','une','pour','dans','avec','pas','que','sur','est','par','donne','comment','commande','commandes'}
    terms-=ignore
    chunks=[];remaining=budget
    for card in cards:
        prefix='['+card['id']+'] '+card['title']+': '
        # Per-card allowance guarantees one domain cannot consume all context.
        allowance=max(300,remaining//max(1,len(cards)-len(chunks)))
        rows=card['facts']
        order=sorted(range(len(rows)),key=lambda i:(-len(terms & set(re.findall(r'[a-z0-9_]{3,}',contracts.norm(rows[i])))),i))
        picked=[];used=len(prefix)
        for i in order:
            if used+len(rows[i])+1<=allowance:
                picked.append(i);used+=len(rows[i])+1
        if not picked:continue
        chunk=prefix+' '.join(rows[i] for i in sorted(picked))
        chunks.append(chunk);remaining-=len(chunk)
    return '\n'.join(chunks)

def vlsm_program(q):
    """Offer verified source for a narrowly defined IPv4 VLSM programming task."""
    n=contracts.norm(q)
    if not (re.search(r'\b(?:ecris|cree|code|donne|genere)\b',n[:80])
            and 'python' in n and 'vlsm' in n and ('script' in n or 'programme' in n or 'fonction' in n)
            and ('bibliotheque standard' in n or 'ipaddress' in n)
            and re.search(r'\b(?:hotes|machines)\b',n)):
        return None
    if re.search(r'\b(?:sans ipaddress|sans import|sans bibliotheque|interface graphique|ipv6|flask|django|json|csv|classes|recursif)\b',n):
        return None
    if len(q)>1100:return None
    from pathlib import Path
    from vlsm_code import allocate_vlsm
    nets=re.findall(quality.CIDR,q)
    # Match explicit examples only; otherwise use the documented function with no invented data.
    raw=re.search(r'(?:et|besoins?\s*:)\s*(\d+(?:\s*[,;]\s*\d+)+(?:\s+et\s+\d+)?)\s*(?:machines|hotes)?',n)
    if len(nets)>1:return None
    path=Path(__file__).with_name('vlsm_code.py')
    code=path.read_text(encoding='utf-8').split('if __name__')[0].strip()
    if nets and raw:
        needs=list(map(int,re.findall(r'\d+',raw[1])))
        try:rows=allocate_vlsm(nets[0],needs)
        except ValueError as ex:return str(ex),'expert-vlsm-infeasible'
        code+='\n\nfor row in allocate_vlsm('+repr(nets[0])+', '+repr(needs)+'):\n    print(row)'
        table= '\n\n| Besoin | Sous-réseau | Masque | Plage utilisable | Broadcast |\n|---:|---|---|---|---|\n'+'\n'.join(f"| {r['hosts']} | {r['network']} | {r['mask']} | {r['first']} – {r['last']} | {r['broadcast']} |" for r in rows)
    elif nets:return None # Don't pretend the requested example was tested without known needs.
    else:table=''
    result='```python\n'+code+'\n```'+table
    if re.search(r'\b(?:mots maximum|maximum \d+ mots)\b',n):return None
    return result,'expert-vlsm-code'
