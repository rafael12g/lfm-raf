"""Integration and training-artifact checks; not a language model evaluator."""
import json, os, time, unittest
import contracts, free, quality, router

class NovaTests(unittest.TestCase):
    def test_artifact(self):
        d,w=router.model()
        self.assertEqual(len(w)+len(d['bias']),102425)
        self.assertLess(len(w)+len(d['bias']),300_000_000)
        self.assertEqual(len(d['labels']),25)
        self.assertTrue(all(x in {c['id'] for c in quality.cards()}|{'other'} for x in d['labels']))

    def test_retrieval_reproduces_report(self):
        report=json.loads((router.ROOT/'training/router_report.json').read_text(encoding='utf-8'))
        rows=report['test_hybrid']['examples']
        correct=0
        for row in rows:
            got=[c['id'] for c in quality.retrieve(row['prompt'])]
            self.assertEqual(got,row['retrieved'],row)
            correct+=row['expected'] in got if row['expected']!='other' else not got
        self.assertEqual(correct,report['test_hybrid']['correct'])

    def test_lexical_precedence(self):
        q="DNS nslookup timeout"
        self.assertEqual(quality.retrieve(q),quality.lexical_retrieve(q))
        self.assertFalse(quality.retrieve('Bonjour'))
        self.assertFalse(quality.retrieve('Écris un poème sur la lune.'))

    def test_fallback_disable(self):
        q="Pourquoi un miroir de disques ne protège pas contre une suppression accidentelle ? Réponds en une phrase."
        self.assertFalse(quality.lexical_retrieve(q))
        self.assertEqual([x['id'] for x in quality.retrieve(q)],['backup'])
        previous=os.environ.get('NOVA_DISABLE_ROUTER')
        os.environ['NOVA_DISABLE_ROUTER']='1'
        try:self.assertFalse(quality.retrieve(q))
        finally:
            if previous is None:del os.environ['NOVA_DISABLE_ROUTER']
            else:os.environ['NOVA_DISABLE_ROUTER']=previous

    def test_ip_template_and_bypass(self):
        q="Écris une fonction Python is_ipv4(s) utilisant ipaddress qui rejette les IPv6. Code seulement."
        def forbidden(*args):self.fail('No LLM needed for this isolated task')
        trace={}
        reply,ok=free.solve('mock',q,[],1024,False,call=forbidden,trace=trace)
        self.assertTrue(ok)
        self.assertTrue(trace['expert_used'])
        self.assertEqual(trace['route'],'expert-ipv4-function')
        self.assertEqual(trace['model_calls'],0)
        self.assertTrue(all(c.passed for c in contracts.ipv4_checks(reply)))
        self.assertFalse(contracts.ipv4_standalone('Écris une fonction Python is_ipv4(s) et explique le diagnostic DNS.'))
        self.assertFalse(contracts.ipv4_standalone('Écris une fonction Python is_ipv4(s) sans import, avec regex.'))
        self.assertFalse(contracts.ipv4_standalone('Écris une fonction Python is_ipv4(s) utilisant uniquement la bibliothèque standard sans ipaddress.'))
        self.assertTrue(contracts.ipv4_standalone(q))

    def test_ip_version(self):
        code='```python\nimport ipaddress\ndef is_ipv4(s):\n    try:\n        return ipaddress.ip_address(s).version == 4\n    except ValueError:\n        return False\n```'
        self.assertTrue(all(c.passed for c in contracts.ipv4_checks(code)))

    def test_learned_trace(self):
        q="Pourquoi un miroir de disques ne protège pas contre une suppression accidentelle ? Réponds en une phrase."
        trace={}; seen=[]
        def mock(*args):
            seen.append(args)
            return ("Le miroir réplique la suppression sur les deux disques; une copie indépendante permet la restauration.",'',False,'stop')
        answer,ok=free.solve('mock',q,[],1024,False,mock,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(trace['retrieval'],'learned-fallback')
        self.assertEqual(trace['sources'],['backup'])
        self.assertIn('RAID',seen[0][1][0]['content'])

def run():
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NovaTests))
    if not res.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':run()
