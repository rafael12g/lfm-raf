import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import free as f

def self_test():
    r=f.vlsm('192.168.10.0/24',[100,50,25,10])
    assert '192.168.10.224/28' in r and '192.168.10.239' in r and 'libres : 16' in r
    assert f.calc('12*7')==84
    assert 'Hôtes utilisables : 62' in f.tool('/ip 192.168.10.128/26')
    for invalid in ([],[1000],[-1]):
        try:f.vlsm('192.168.1.0/24',invalid)
        except ValueError:pass
        else:raise AssertionError(invalid)
    q='Un poste Windows ne joint pas le serveur HTTPS 192.168.30.10 sur le port TCP 443. Donne les commandes de diagnostic.'
    assert f.target(q)==('192.168.30.10',443)
    assert f.issues(q,'Test-NetConnection 192.168.30.10 -Port=443')
    assert f.issues(q,'Test-NetConnection 192.168.30.10 -Port 53')
    assert not f.issues(q,'Test-NetConnection 192.168.30.10 -Port 443')
    assert f.issues(q,'Get-NetAdapterInterfaceAddress')
    assert f.retrieve('VLAN 443 DNS')==''
    calls=[]
    def mock(*args):
        calls.append(args)
        return ('Test-NetConnection 192.168.30.10 -Port 443','',False,'stop')
    assert f.solve('mock',q,[],640,False,mock,use_expert=False)[1] and len(calls)==1
    assert calls[0][2] is False
    calls.clear()
    assert f.solve('mock',q,[],640,False,mock,force_thinking=True,use_expert=False)[1] and calls[0][2] is True
    seq=iter([('','loop',False,'length'),('Test-NetConnection 192.168.30.10 -Port=443','',False,'stop'),('Test-NetConnection 192.168.30.10 -Port 443','',False,'stop')])
    calls.clear()
    def retry(*args):
        calls.append(args);return next(seq)
    assert f.solve('mock',q,[],1400,False,retry,mode='boost',use_expert=False)[1]
    assert [a[2] for a in calls]==[True,False,False]
    assert 'Use -Port' in calls[-1][1][0]['content']
    calls.clear()
    assert f.solve('mock',q,[],1600,False,mock,mode='free')[1]
    assert len(calls)==1 and calls[0][2] is False and calls[0][1][0]['role']=='user'
    q2="Un client Windows atteint un serveur Linux par son adresse IP, mais la connexion TCP au serveur HTTPS 10.20.30.40 sur le port TCP 8443 expire. Propose un diagnostic. N'invente pas d'adresse source."
    assert f.route(q2,'turbo') is False
    assert f.route('Compare ces deux approches','turbo') is True
    assert f.route('Bonjour','turbo') is False
    good='Test-NetConnection 10.20.30.40 -Port 8443\nSur Linux : ss -lntp ; tcpdump -ni any tcp port 8443.'
    assert not f.issues(q2,good)
    assert f.issues(q2,good+'\nsudo ufw allow 8443/tcp')
    assert f.issues(q2,good+'\nnetsh advfirewall firewall add rule dir=out localport=8443')
    assert f.issues(q2,good+'\nSource 192.168.10.45')
    assert f.issues(q2,'Test-NetConnection 10.20.30.40:8443')
    assert f.issues(q2,'Test-NetConnection 10.20.30.40 -Port 8443')
    import quality as qual
    # Extra knowledge and expert regression checks, independent from Ollama.
    assert len(qual.cards())>=24
    assert qual.retrieve('Bonjour')==[]
    assert 'dns' not in [c['id'] for c in qual.retrieve('Diagnostic TCP port 8443 serveur Linux')]
    assert 'docker' in [c['id'] for c in qual.retrieve('Docker conteneur port mapping')]
    assert qual.endpoint('serveur 10.1.1.1 port TCP 443 et serveur 10.1.1.2 port TCP 80') is None
    assert qual.expert('Écris un script Python VLSM du réseau 10.0.0.0/24. Besoins : 50, 20.',f.vlsm) is None
    assert qual.expert('Calcule le broadcast 10.3.8.200/26',f.vlsm).kind=='cidr'
    assert 'Hôtes utilisables : 2' in qual.subnet_report('10.0.0.0/31')
    assert 'Hôtes utilisables : 1' in qual.subnet_report('10.0.0.17/32')
    assert qual.extra_issues('Python','```python\ndef f(\n```')
    assert not qual.extra_issues('Python','```python\ndef f():\n    return 42\n```')
    assert qual.extra_issues('Python','```python\nimport ipaddress\nprint(network.broadcast)\n```')
    assert not qual.extra_issues('Python','```python\nimport ipaddress\nprint(network.broadcast_address)\n```')
    # Evaluate unseen addresses and ports, plus all deterministic cases in the screening suite.
    import suite, pathlib, ipaddress, random
    cases=json.loads((f.ROOT/'suite.json').read_text(encoding='utf-8'))
    counts=[]
    def forbidden(*args):raise AssertionError('Expert workflow must not call model')
    for case in cases[:4]:
        trace={}
        reply,ok=f.solve('mock',case['prompt'],[],768,False,forbidden,trace=trace)
        assert ok and trace['expert_used'] and trace['model_calls']==0
        checks=suite.grade(case,reply)
        assert all(c['passed'] for c in checks), (case['id'],checks)
        counts.extend(checks)
    print(f'4 cas experts distincts : {len(counts)}/{len(counts)} contrôles textuels réussis.')
    # Deterministic generated test cases: 80 allocations, always feasible.
    rng=random.Random(15)
    for i in range(80):
        needs=[rng.randint(1,28) for _ in range(rng.randint(1,7))]
        parent=ipaddress.IPv4Network(f'10.{i}.0.0/24')
        table=f.vlsm(str(parent),needs)
        networks=[]
        for line in table.splitlines()[2:2+len(needs)]:
            parts=line.strip('| ').split('|')
            n=ipaddress.IPv4Network(parts[1].strip())
            assert n.subnet_of(parent) and n.num_addresses-2>=int(parts[0])
            assert not any(n.overlaps(old) for old in networks)
            assert str(n.broadcast_address)==parts[-1].strip()
            networks.append(n)
        assert len(networks)==len(needs)
    # Raw FREE bypasses expert; model-only path remains comparable.
    trace={}
    assert f.solve('mock',q,[],768,False,forbidden,trace=trace)[1] and trace['expert_used']
    assert not f.complete(('partial','',False,'length'))
    # Exercise the real transport/parser against a loopback mock HTTP server.
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert data['think'] is True and data['options']['num_predict']==640
            self.send_response(200);self.send_header('Content-Type','application/x-ndjson');self.end_headers()
            for item in [{'message':{'thinking':'Check.'},'done':False},{'message':{'content':'84'},'done':False},{'done':True,'done_reason':'stop','eval_count':10,'eval_duration':100000000,'prompt_eval_count':20,'prompt_eval_duration':100000000}]:
                self.wfile.write((json.dumps(item)+'\n').encode())
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    original=f.URL
    try:
        f.URL=f'http://127.0.0.1:{server.server_port}/api/chat'
        metrics=[]
        assert f.chat('mock',[{'role':'user','content':'12*7'}],True,640,metrics=metrics)==('84','Check.',False,'stop')
        assert metrics[0]['generation_tps']==100.0 and metrics[0]['prompt_tps_uncached']==200.0
    finally:
        f.URL=original;server.shutdown();server.server_close();thread.join()
    print('Tests hérités V15 OK : outils, modes, reprise ciblee, controles et transport HTTP simule.')

    # Benchmark via mock transport, export with BOM and all metrics.
    import benchmark,tempfile
    from pathlib import Path
    old=f.chat
    def transport(*args,metrics=None):
        metrics.append({'generation_tps':100,'stop':'stop'})
        return ('Bonjour.','',False,'stop')
    try:
        f.chat=transport
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'result.json'
            report=benchmark.run_benchmark('mock','Bonjour',['turbo'],out)
            assert out.read_bytes().startswith(b'\xef\xbb\xbf')
            assert json.loads(out.read_text(encoding='utf-8-sig'))==report
            assert report['results'][0]['calls'][0]['generation_tps']==100
    finally:f.chat=old

if __name__=='__main__':self_test()
