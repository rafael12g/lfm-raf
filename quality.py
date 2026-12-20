"""Small deterministic expert engine. No generated code or shell commands are executed."""
from __future__ import annotations
import ast, ipaddress, json, re, unicodedata
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
IP=r'(?:\d{1,3}\.){3}\d{1,3}'
CIDR=IP+r'/\d{1,2}'
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if not unicodedata.combining(c))
def has(text,term):
    return re.search(r'(?<!\w)'+re.escape(norm(term))+r'(?!\w)',text) is not None

@lru_cache(maxsize=1)
def cards():
    return json.loads((ROOT/'knowledge.json').read_text(encoding='utf-8'))

def lexical_retrieve(q):
    """Anchor-gated lexical matching; no DNS facts on unrelated raw-IP TCP tasks."""
    qn=norm(q)
    selected=[]
    for card in cards():
        anchors=[x for x in card['anchors'] if has(qn,x)]
        if not anchors:continue
        matched=[x for x in card['keys'] if has(qn,x)]
        score=sum(2 if ' ' in x or '-' in x else 1 for x in matched)+len(anchors)*2
        if score>=3:selected.append((score,card))
    selected.sort(key=lambda t:(-t[0],t[1]['id']))
    return [card for _,card in selected[:2]]

@lru_cache(maxsize=256)
def _retrieval_plan(q,disable_learned,disable_deep,disable_moe):
    selected=lexical_retrieve(q)
    if selected:return tuple(c['id'] for c in selected),'lexical'
    if disable_learned:return (), 'none'
    # The neural encoder is only consulted when no explicit anchor matches.
    linear=None
    if not disable_deep:
        try:
            import encoder_router
            if encoder_router.priority()=='nova-first':
                import router
                linear=router.fallback(q)
                if linear:return (linear,), 'learned-fallback'
            if not disable_moe:
                import moe_router
                chosen=moe_router.try_route(q)
                if chosen is not None:
                    label,source=chosen
                    return ((label,) if label and label in {c['id'] for c in cards()} else ()), source
            label=encoder_router.fallback(q)
            if label and label in {c['id'] for c in cards()}:
                return (label,), 'neural-fallback'
        except (OSError,ValueError,TypeError,KeyError,ImportError):
            pass
    try:
        import router
        label=router.fallback(q)
    except (OSError,ValueError,TypeError,KeyError,ImportError):
        return (), 'none'
    return ((label,),'learned-fallback') if label and label in {c['id'] for c in cards()} else ((),'none')

def retrieval_plan(q):
    import os
    ids,source=_retrieval_plan(q[:12000],os.getenv('NOVA_DISABLE_ROUTER')=='1',os.getenv('ORION_DISABLE_ENCODER')=='1',os.getenv('HELIOS_DISABLE_MOE')=='1')
    index={c['id']:c for c in cards()}
    return [index[i] for i in ids],source

def retrieve(q):
    return retrieval_plan(q)[0]

def evidence(q):
    selected=retrieve(q)
    return '\n'.join('['+card['id']+'] '+card['title']+': '+' '.join(card['facts']) for card in selected)[:2600]

def knowledge(q):
    qn=norm(q).strip()
    for c in cards():
        if qn==c['id']:return c['title']+'\n- '+'\n- '.join(c['facts'])+ ('\nRéférence : '+c['source'] if c['source'] else '\nFiche locale de synthèse.')
    hits=retrieve(q)
    if not hits:return 'Aucune fiche correspondante. /sources liste les identifiants.'
    return '\n\n'.join(knowledge(c['id']) for c in hits)

@dataclass(frozen=True)
class Expert:
    answer:str
    kind:str

def endpoint(q):
    found=set()
    # Only associate explicit TCP/HTTPS/server endpoints, never arbitrary IPs in a description.
    for pattern in [r'(?:serveur|server|destination|cible)[^\n]{0,55}?('+IP+r')\s*(?:sur le |au |,?\s*)?(?:port\s*(?:tcp\s*)?|:)\s*(\d{1,5})\b',
                    r'(?:https?://)?('+IP+r'):(\d{1,5})\b']:
        for m in re.finditer(pattern,q,re.I):
            try:
                ip=str(ipaddress.IPv4Address(m[1]));port=int(m[2])
                if 1<=port<=65535:found.add((ip,port))
            except ValueError:pass
    return next(iter(found)) if len(found)==1 else None

def tcp_workflow(q,ip,port):
    qn=norm(q)
    windows=has(qn,'windows')
    linux_client=bool(re.search(r'client\s+(?:linux|debian|ubuntu|fedora)',qn))
    linux_server=bool(re.search(r'serveur[^.\n]{0,90}\b(?:linux|debian|ubuntu|fedora)\b',qn) or re.search(r'\b(?:linux|debian|ubuntu|fedora)\b',qn) and not linux_client)
    steps=[]
    if windows:
        steps.append(f"**Client Windows – PowerShell** : `Test-NetConnection {ip} -Port {port}`. Relever TcpTestSucceeded, SourceAddress et RemoteAddress; comparer avec le client fonctionnel si disponible. Si échec, `route print` pour contrôler la route sélectionnée.")
    if linux_client or not windows:
        steps.append(f"**Client Linux (si concerné)** : `ip route get {ip}` puis `nc -vz -w 3 {ip} {port}` (netcat installé). Comparer le résultat depuis un client autorisé si disponible.")
    if linux_server:
        steps.append(f"**Serveur Linux** : `sudo ss -lntp 'sport = :{port}'` (inclut les écoutes wildcard). Pendant un nouvel essai du client, `sudo timeout 20s tcpdump -ni any 'tcp port {port}'` (si installé). Identifier le flux à partir de l'adresse source réelle; lire `sudo nft list ruleset` si nftables est utilisé.")
    else:
        steps.append(f"**Serveur** : contrôler une écoute sur TCP {port}, ses journaux et la capture réseau. Examiner les règles et compteurs du pare-feu traversé (sans supposer son produit).")
    return "\n\n".join(steps)+f"""

**Lecture de la capture**
- Aucun SYN vu au serveur : chercher le blocage en amont ou vérifier le point de capture; cela ne prouve pas une absence d'émission.
- SYN reçu sans SYN-ACK : vérifier l'écoute, le filtrage local et le chemin retour.
- SYN-ACK émis sans ACK : examiner le trajet retour et le client. RST : refus actif possible. Handshake établi : contrôler l'application, puis TLS si HTTPS.

**Correction et validation** : si une règle est réellement en cause, autoriser uniquement la source ou le sous-réseau habilité mesuré → {ip}, TCP {port}; conserver les autres restrictions. Ne pas inventer une adresse source. Refaire le test TCP, puis un test applicatif et vérifier qu'une source non autorisée reste bloquée."""
def dns_workflow(q,server,name):
    return f"""**Diagnostic DNS (Windows)** : l'accessibilité IP ne garantit pas la résolution de noms.

1. `ipconfig /all` puis `Get-DnsClientServerAddress` pour vérifier le résolveur configuré.
2. `Resolve-DnsName -Name {name} -Server {server} -DnsOnly` ; comparer avec un nom interne connu si pertinent. Timeout : absence de réponse; NXDOMAIN : nom inexistant selon la réponse; SERVFAIL : échec du traitement.
3. `Test-NetConnection {server} -Port 53` teste TCP seulement, pas UDP ni la résolution. Examiner les flux UDP/TCP 53.
4. Si le résolveur est un serveur Windows DNS : `Get-Service DNS`, `Get-DnsServerForwarder` (module DnsServer), journaux, redirecteurs et récursion. Si autre OS, vérifier le service réel et ses journaux.
5. Corriger la cause confirmée (service, filtrage, redirecteur, configuration). Garder le DNS interne en environnement AD. Refaire la résolution puis le test de l'application. Ne pas réinstaller."""
def subnet_report(net):
    n=ipaddress.IPv4Network(net,strict=False)
    if n.prefixlen<=30:
        first,last=n.network_address+1,n.broadcast_address-1
        count=n.num_addresses-2
        broad=str(n.broadcast_address)
    else:
        first,last=n.network_address,n.broadcast_address
        count=n.num_addresses
        broad='sans broadcast dirigé (cas /31 point-à-point ou /32)'
    return f'Réseau : {n}\nMasque : {n.netmask}\nTotal : {n.num_addresses} adresses\nHôtes utilisables : {count}\nPlage : {first} à {last}\nBroadcast : {broad}'
def expert(q, vlsm):
    """Strict routing; skip when the user requests source code or a different task."""
    qn=norm(q)
    if re.search(r'\b(?:script|programme|code|algorithme|fonction|python|expliquer le code)\b',qn):
        return None
    if re.search(r'\b(?:vlsm|sous-reseaux)\b',qn):
        nets=re.findall(CIDR,q)
        h=re.search(r'(?:besoins?\s*(?:en hotes)?\s*:|(?:accueillir|contenir)\s+(?:respectivement\s+)?)([\d ,;et]+)',qn)
        if len(nets)==1 and h:
            needs=list(map(int,re.findall(r'\d+',h[1])))
            if 1<=len(needs)<=32:return Expert(vlsm(nets[0],needs),'vlsm')
    nets=re.findall(CIDR,q)
    if len(nets)==1 and re.search(r'\b(?:calcule|calculer|combien|broadcast|masque|plage)\b',qn) and not re.search(r'\b(?:deux|plusieurs|vlan|pare-feu|tcp|dns|vlsm|sous-reseaux)\b',qn):
        return Expert(subnet_report(nets[0]),'cidr')
    m=re.fullmatch(r'(?:combien d[’\']?hotes(?: utilisables)? (?:dans|pour|possede) (?:un (?:reseau )?)?|nombre d[’\']hotes(?: utilisables)? (?:dans |pour )?)/(\d{1,2})\s*\??',qn)
    if m:
        return Expert(subnet_report('0.0.0.0/'+m[1]),'cidr')
    ep=endpoint(q)
    is_diag=bool(re.search(r'diagnostic|depann|propose.*commande|causes probables|filtrage',qn))
    if ep and is_diag and not re.search(r'\budp\b',qn):
        return Expert(tcp_workflow(q,*ep),'diagnostic-tcp')
    if is_diag and 'windows' in qn and 'nslookup' in qn and re.search(r'timeout|echec|expire',qn):
        ds=re.search(r'\bDNS\s*:\s*('+IP+r')',q,re.I)
        name=re.search(r'\bnslookup\s+([a-z0-9][a-z0-9.-]*\.[a-z]{2,63})\b',q,re.I)
        if ds and name:return Expert(dns_workflow(q,str(ipaddress.IPv4Address(ds[1])),name[1]),'diagnostic-dns')
    return None

def python_issues(answer):
    issues=[]
    for code in re.findall(r'```python\s*\n(.*?)```',answer,re.I|re.S):
        try:compile(code,'<generated>','exec')
        except SyntaxError as e:issues.append(f'Python syntax error line {e.lineno}: {e.msg}')
        for attr in ('network.broadcast','network.prefix_length'):
            if attr in code and 'ipaddress' in code and not (attr=='network.broadcast' and re.search(r'network\.broadcast_address',code) and not re.search(r'network\.broadcast\b',code)):
                issues.append('Use the documented ipaddress network attributes broadcast_address and prefixlen.')
    return issues

def extra_issues(q,answer):
    errors=python_issues(answer)
    an=norm(answer)
    if re.search(r'absence de syn[ /-]*ack[^\n]{0,100}n.a pas envoye le syn',an):
        errors.append('Missing SYN-ACK does not prove that the client did not send a SYN.')
    if re.search(r'ping[^\n]{0,60}(?:prouve|garantit|confirme)[^\n]{0,35}(?:dns|service tcp)',an) and not re.search(r'ping[^\n]{0,60}\b(?:ne|pas)\b',an):
        errors.append('ICMP is not validation of a DNS or TCP service.')
    if re.search(r'\b(?:ntdss?\.dit|dcimes\.txt)\b',an) and ('dns' in norm(q)) and re.search(r'(?:modifier|ajouter|editer|ouvrir)[^\n]{0,60}ntds',an):
        errors.append('Do not edit NTDS.dit to repair client DNS.')
    return errors
