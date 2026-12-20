"""Small targeted quality contracts. No generated code is executed.

The IPv4 checker interprets only a bounded, explicitly supported AST subset
using trusted stdlib primitives; unsupported code is not marked correct.
"""
from __future__ import annotations
import ast
import ipaddress
import re
import unicodedata
from dataclasses import dataclass

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c))

IPV4_CODE = """from ipaddress import IPv4Address

def is_ipv4(s):
    if not isinstance(s, str):
        return False
    try:
        IPv4Address(s)
        return True
    except ValueError:
        return False"""

def ipv4_task(q):
    n = norm(q)
    return bool(re.search(r'\bis_ipv4\b', n) and 'ipv4' in n and ('fonction' in n or 'function' in n))

def ipv4_standalone(q):
    """Use a trusted function only for an unambiguous single-purpose request."""
    n=norm(q)
    if not ipv4_task(q) or not re.match(r'^\s*(?:ecris|cree|code|donne|write|implement)\b',n):
        return False
    if len(n)>550 or re.search(r'\b(?:vlsm|vlan|dns|kerberos|diagnostic|regex|expression reguliere|sans ipaddress|sans import|sans bibliotheque|explique|explanation|tests? unitaires|plusieurs fonctions|ipv6 uniquement)\b',n):
        return False
    if not re.search(r'\b(?:ipaddress|bibliotheque standard|standard library)\b',n):
        return False
    if not re.search(r'\b(?:valid[ea]?[rs]?|valide|validation|rejett?e|rejeter|refuse|accept[ea]|true|false)\b',n):
        return False
    if re.search(r'\b(?:puis|ensuite|compare|liste|plusieurs|inverse|retourne false pour les ipv4|return false for ipv4)\b',n):
        return False
    return True

def exact_lines(q):
    """Only unambiguous tasks listing literal words, not arbitrary formatting."""
    n = norm(q)
    if not (re.search(r'\bexactement\b', n) and 'ligne' in n and ':' in q):
        return None
    if not re.search(r'(?:mots suivants|words following)', n):
        return None
    raw = q.rsplit(':', 1)[1].strip().rstrip('.')
    items = [w.strip() for w in raw.split(',')]
    if not (2 <= len(items) <= 20 and all(re.fullmatch(r'[^\W\d_]+', w) for w in items)):
        return None
    if not re.search(r'\b(?:sans liste|sans ponctuation|propre ligne|par ligne)\b', n):
        return None
    count = re.search(r'\bexactement\s+(?:les\s+)?(\d+|deux|trois|quatre|cinq|six|sept|huit|neuf|dix)\b', n)
    if count:
        words = dict(zip(['deux','trois','quatre','cinq','six','sept','huit','neuf','dix'], range(2,11)))
        c = int(count[1]) if count[1].isdigit() else words[count[1]]
        if c != len(items):
            return None
    return '\n'.join(items)

class Unsupported(Exception):
    pass

class Returning(Exception):
    def __init__(self, value):
        self.value = value

ALLOWED = {'IPv4Address':ipaddress.IPv4Address, 'IPv6Address':ipaddress.IPv6Address,
           'ip_address':ipaddress.ip_address,'AddressValueError':ipaddress.AddressValueError}
BUILTINS = {'str':str,'int':int,'bool':bool,'len':len,'isinstance':isinstance,
            'ValueError':ValueError,'TypeError':TypeError,'Exception':Exception,
            'all':all,'any':any}
MODULE = object()
CALLABLES = tuple(ALLOWED.values()) + tuple(BUILTINS.values())

class Reader:
    def __init__(self, env):
        self.env = env
        self.steps = 0

    def tick(self):
        self.steps += 1
        if self.steps > 400:
            raise Unsupported('budget AST')

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Constant) and type(n.value) in (str,int,bool,type(None)):
            if isinstance(n.value,str) and len(n.value)>256 or type(n.value) is int and abs(n.value)>10**12:
                raise Unsupported('literal')
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in self.env:
                raise Unsupported('nom '+n.id)
            return self.env[n.id]
        if isinstance(n, ast.Attribute):
            receiver=self.expr(n.value)
            if receiver is MODULE and n.attr in ALLOWED:
                return ALLOWED[n.attr]
            if type(receiver) in (ipaddress.IPv4Address,ipaddress.IPv6Address) and n.attr=='version':
                return receiver.version
            raise Unsupported('attribut')
        if isinstance(n,(ast.Tuple,ast.List)):
            if len(n.elts)>16: raise Unsupported('liste')
            return tuple(self.expr(x) for x in n.elts)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op,ast.Not):
            return not self.expr(n.operand)
        if isinstance(n,ast.BoolOp):
            result = None
            for x in n.values:
                result=self.expr(x)
                if isinstance(n.op,ast.And) and not result or isinstance(n.op,ast.Or) and result:
                    break
            return result
        if isinstance(n,ast.Compare):
            a=self.expr(n.left)
            for op,node in zip(n.ops,n.comparators):
                b=self.expr(node)
                if isinstance(op,ast.Eq): ok=a==b
                elif isinstance(op,ast.NotEq): ok=a!=b
                elif isinstance(op,ast.LtE): ok=a<=b
                elif isinstance(op,ast.Lt): ok=a<b
                elif isinstance(op,ast.GtE): ok=a>=b
                elif isinstance(op,ast.Gt): ok=a>b
                elif isinstance(op,ast.Is): ok=a is b
                elif isinstance(op,ast.IsNot): ok=a is not b
                else: raise Unsupported('comparaison')
                if not ok: return False
                a=b
            return True
        if isinstance(n,ast.Subscript):
            seq=self.expr(n.value);idx=self.expr(n.slice)
            if type(seq) not in (str,list,tuple) or type(idx) is not int: raise Unsupported('index')
            return seq[idx]
        if isinstance(n,ast.GeneratorExp):
            if len(n.generators)!=1: raise Unsupported('generator')
            g=n.generators[0]
            if g.is_async or g.ifs or not isinstance(g.target,ast.Name): raise Unsupported('generator')
            values=self.expr(g.iter)
            if type(values) not in (list,tuple,str) or len(values)>32: raise Unsupported('generator length')
            name=g.target.id; old=self.env.copy()
            try:
                result=[]
                for v in values:
                    self.env[name]=v
                    result.append(self.expr(n.elt))
                return tuple(result)
            finally: self.env=old
        if isinstance(n,ast.Call):
            if n.keywords or len(n.args)>4: raise Unsupported('call')
            vals=[self.expr(x) for x in n.args]
            if isinstance(n.func,ast.Attribute):
                receiver=self.expr(n.func.value)
                # No general getattr: only literal whitelisted string operations.
                if type(receiver) is str:
                    if n.func.attr=='split' and len(vals)==1 and type(vals[0]) is str:
                        return receiver.split(vals[0])
                    if n.func.attr=='isdigit' and not vals: return receiver.isdigit()
                    if n.func.attr=='isascii' and not vals: return receiver.isascii()
                    if n.func.attr=='startswith' and len(vals)==1 and type(vals[0]) is str: return receiver.startswith(vals[0])
                    raise Unsupported('methode str')
                if receiver is MODULE and n.func.attr in ALLOWED: fn=ALLOWED[n.func.attr]
                else: raise Unsupported('methode')
            else: fn=self.expr(n.func)
            if not any(fn is candidate for candidate in CALLABLES): raise Unsupported('appel inconnu')
            if fn in (ValueError,TypeError,Exception,ipaddress.AddressValueError): raise Unsupported('constructeur')
            return fn(*vals)
        raise Unsupported(type(n).__name__)

    def body(self,statements):
        for s in statements:
            self.tick()
            if isinstance(s,ast.Return):
                raise Returning(self.expr(s.value) if s.value else None)
            if isinstance(s,ast.Expr): self.expr(s.value)
            elif isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name):
                self.env[s.targets[0].id]=self.expr(s.value)
            elif isinstance(s,ast.If): self.body(s.body if self.expr(s.test) else s.orelse)
            elif isinstance(s,ast.Try) and not s.finalbody:
                try: self.body(s.body)
                except (Returning,Unsupported): raise
                except (ValueError,TypeError,IndexError) as err:
                    caught=False
                    for h in s.handlers:
                        handler=self.expr(h.type) if h.type else Exception
                        classes=handler if type(handler) is tuple else (handler,)
                        if not all(any(c is allowed for allowed in (ValueError,TypeError,Exception,ipaddress.AddressValueError,IndexError)) for c in classes):
                            raise Unsupported('exception')
                        if isinstance(err,classes):
                            if h.name: self.env[h.name]=str(err)
                            self.body(h.body);caught=True;break
                    if not caught: raise
                else: self.body(s.orelse)
            elif isinstance(s,ast.Pass): pass
            else: raise Unsupported(type(s).__name__)

def parse_ipv4(answer):
    blocks=re.findall(r'```(?:python|py)\s*\n(.*?)```',answer,re.I|re.S)
    code=next((x for x in blocks if re.search(r'\bdef\s+is_ipv4\s*\(',x)),None)
    if code is None: raise Unsupported('bloc is_ipv4 absent')
    if len(code)>6000: raise Unsupported('code trop long')
    tree=ast.parse(code)
    if sum(1 for _ in ast.walk(tree))>250: raise Unsupported('AST trop grand')
    env=dict(BUILTINS)
    f=None
    for s in tree.body:
        if isinstance(s,ast.Import):
            for alias in s.names:
                if alias.name!='ipaddress': raise Unsupported('import')
                env[alias.asname or alias.name]=MODULE
        elif isinstance(s,ast.ImportFrom) and s.module=='ipaddress' and s.level==0:
            for alias in s.names:
                if alias.name not in ALLOWED: raise Unsupported('import')
                env[alias.asname or alias.name]=ALLOWED[alias.name]
        elif isinstance(s,ast.FunctionDef) and s.name=='is_ipv4' and f is None:
            f=s
        else: raise Unsupported('code hors fonction')
    if f is None or f.decorator_list or len(f.args.args)!=1 or f.args.posonlyargs or f.args.kwonlyargs or f.args.vararg or f.args.kwarg or f.args.defaults:
        raise Unsupported('signature')
    return f,env

@dataclass(frozen=True)
class Check:
    name:str
    passed:bool
    detail:str

def ipv4_checks(answer):
    cases=[('192.168.10.45',True),('0.0.0.0',True),('255.255.255.255',True),
           ('::1',False),('2001:db8::1',False),('::ffff:192.0.2.1',False),
           ('256.1.1.1',False),('1.2.3',False),('1.2.3.4.5',False),('',False),
           ('abc',False),(' 1.2.3.4',False),('01.2.3.4',False),('１.２.３.４',False)]
    try:f,env=parse_ipv4(answer)
    except (Unsupported,SyntaxError,RecursionError) as e:
        return [Check('IPv4 : analyse possible',False,str(e))]
    checks=[]
    for inp,want in cases:
        r=Reader({**env,f.args.args[0].arg:inp})
        try:
            r.body(f.body);got=None
        except Returning as result: got=result.value
        except Unsupported as exc: return [Check('IPv4 : analyse possible',False,'AST non pris en charge : '+str(exc))]
        except (ValueError,TypeError,IndexError,OverflowError,RecursionError) as exc: got=type(exc).__name__
        passed=type(got) is bool and got==want
        checks.append(Check('IPv4 '+repr(inp),passed,f'attendu={want}; observé={got!r}'))
    return checks

# Explicit errors from the V15 and community-model transcripts, not a global verifier.
BAD_COMMANDS = {
 'Test-DNS':'Use Resolve-DnsName.',
 'Test-Ping':'Use Test-Connection.',
 'Get-SSRD':'Use Resolve-DnsName -Type SRV.',
 'Resolve-ServantName':'Use Resolve-DnsName.',
 'Get-ServantName':'Use Resolve-DnsName.',
 'Reset-KerberosTicket':'Use klist for ticket inspection; no speculative reset.',
 'Get-NetAdapterInterfaceAddress':'Use Get-NetIPAddress.',
 'Get-NetNSMappedDomain':'Use Resolve-DnsName.'
}
def command_issues(q,a):
    errors=[]
    # Restrict command checks to questions asking for commands/diagnostics.
    if not re.search(r'command|diagnostic|depann|powershell|windows|docker|linux',norm(q)):
        return errors
    for name,fix in BAD_COMMANDS.items():
        if re.search(r'(?<![\w-])'+re.escape(name)+r'(?![\w-])',a,re.I):
            errors.append(name+' is not a standard cmdlet. '+fix)
    for pattern,msg in [
        (r'Test-NetConnection[^\n]*-Count\b','Test-NetConnection has no -Count parameter.'),
        (r'Get-NetRoute[^\n]*DestinationIP\b','Get-NetRoute uses DestinationPrefix.'),
        (r'Get-NetRoute[^\n]*["\']0\.0\.0\.0["\']','Default IPv4 route prefix is 0.0.0.0/0.'),
        (r'\.NetworkSettings\.NetworkMode\b','Docker inspect network mode is .HostConfig.NetworkMode.'),
        (r'Get-ADComputer\s*\|','Get-ADComputer needs a Filter, LDAPFilter or Identity; it does not report local NIC state.'),
        (r'\b(?:_mail|_kdc)\._tcp\.dc\._msdcs\b','Use documented AD SRV record names.'),
        (r'\b(?:ntdss?\.dit|DCIMES\.txt)\b','Do not treat AD database or imaginary files as client DNS configuration.')
    ]:
        if re.search(pattern,a,re.I): errors.append(msg)
    return errors

def factual_issues(q,a):
    nq,na=norm(q),norm(a)
    out=[]
    # Skip quoted code: literal IP constants in Python examples are not scenario facts.
    prose=re.sub(r'```(?:python|py)\s*\n.*?```','',a,flags=re.I|re.S)
    if re.search(r"n.invente (?:aucun|aucune|pas d.?)|sans inventer",nq) and re.search(r'adresse|address',nq):
        known=set(re.findall(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])',q))
        used=set(re.findall(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])',prose))
        # Standard non-target constants (default route and loopback) are not invented endpoints.
        extra=used-known-{'0.0.0.0','127.0.0.1','255.255.255.255'}
        # Standard subnet masks are legitimate derived data.
        for value in tuple(extra):
            try:
                if value.startswith('255.') and ipaddress.IPv4Network('0.0.0.0/'+value): extra.discard(value)
            except ValueError: pass
        if extra: out.append('Use placeholders for IP addresses absent from the prompt: '+', '.join(sorted(extra)))
    if 'raid' in nq and re.search(r'100\s*%|disponibilite garantie',na):
        out.append('RAID does not guarantee 100% availability.')
    if 'rpo' in nq and re.search(r'rpo[^\n]{0,160}(?:entre la derniere sauvegarde[^\n]{0,60}(?:restauration|retablissement))',na):
        out.append('RPO is acceptable data loss in time; RTO is recovery delay.')
    if 'docker' in nq and re.search(r'(?:seul|uniquement)[^\n]{0,70}(?:-p|port publie)[^\n]{0,80}(?:accessible|atteignable)[^\n]{0,40}hote',na):
        out.append('Native Linux hosts may reach bridge container IPs directly; publishing maps a host address/port.')
    if ('active directory' in nq or 'controleur de domaine' in nq or 'kerberos' in nq):
        if re.search(r'\b(?:srv|kerberos)\b[^\n.]{0,130}(?:ping echoue|acceder a internet|serveurs dns qui hebergent)',na):
            out.append('SRV locates service endpoints; Kerberos authenticates using tickets, neither is required for ICMP.')
        if re.search(r'controleur de domaine[^\n]{0,30}hors ligne',na) and re.search(r'(?:repond au ping|ping.*ok)',nq):
            out.append('The DC responds to ICMP in the scenario; do not claim it is offline.')
    for line in na.splitlines():
        if re.search(r'ping[^\n]{0,65}(?:confirme|prouve|garantit)[^\n]{0,100}\bdns\b',line) and not re.search(r'\b(?:ne|pas|seulement|uniquement)\b',line):
            out.append('ICMP reachability does not prove DNS works.')
    return out

def issues(q,a):
    problems=command_issues(q,a)+factual_issues(q,a)
    exact=exact_lines(q)
    if exact is not None and a.rstrip('\n')!=exact:
        problems.append('Return exactly these lines, once, with no prose: '+repr(exact))
    m=re.search(r'(\d+)\s*(?:mots\s*maximum|mots\s*max\b)|(?:maximum|limite[^.\n]{0,16})\s*(\d+)\s*mots',norm(q))
    if m:
        cap=int(m[1] or m[2])
        if len(a.split())>cap: problems.append(f'Word count {len(a.split())} exceeds requested {cap}.')
    if ipv4_task(q):
        tests=ipv4_checks(a)
        bad=[t for t in tests if not t.passed]
        if bad:
            problems.append('IPv4 functional check failed or unsupported: '+ bad[0].detail + '. Use IPv4Address(s), catch ValueError, reject IPv6.')
    return list(dict.fromkeys(problems))
