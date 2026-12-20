"""Regression cases for V16. No live model or generated code execution."""
import unittest
import contracts as c
import free
import suite

def fenced(code):
    return '```python\n'+code+'\n```'

class TitanTests(unittest.TestCase):
    def test_ipv4_reference(self):
        checks=c.ipv4_checks(fenced(c.IPV4_CODE))
        self.assertEqual(len(checks),14)
        self.assertTrue(all(x.passed for x in checks),checks)

    def test_ipv4_wrong_both_versions(self):
        both=fenced('import ipaddress\ndef is_ipv4(s):\n    try:\n        ipaddress.ip_address(s)\n        return True\n    except ValueError:\n        return False')
        self.assertTrue(any(not x.passed for x in c.ipv4_checks(both)))
        self.assertTrue(any(not x.passed for x in c.ipv4_checks(fenced('def is_ipv4(s):\n    return s.isdigit() and len(s.split(".")) == 3'))))
        
    def test_ipv4_other_implementation(self):
        code='import ipaddress\ndef is_ipv4(s):\n    try:\n        return isinstance(ipaddress.ip_address(s), ipaddress.IPv4Address)\n    except ValueError:\n        return False'
        self.assertTrue(all(x.passed for x in c.ipv4_checks(fenced(code))))

    def test_untrusted_not_executed(self):
        for code in ['import os\ndef is_ipv4(s):\n    return os.system("exit 0")', 'def is_ipv4(s):\n    return __import__("os").system("exit 0")', 'def is_ipv4(s):\n    while True: pass', 'def is_ipv4(s):\n    return open("marker","w")']:
            self.assertFalse(all(x.passed for x in c.ipv4_checks(fenced(code))))

    def test_literal_format(self):
        q='Écris exactement les trois mots suivants, chacun sur sa propre ligne, sans liste ni ponctuation : rouge, vert, bleu.'
        self.assertEqual(c.exact_lines(q),'rouge\nvert\nbleu')
        self.assertTrue(c.issues(q,'rouge\nvert\nbleu\nrouge\nvert\nbleu'))
        self.assertIsNone(c.exact_lines('Donne exactement cinq noms de distributions Linux.'))
        self.assertIsNone(c.exact_lines('Écris exactement les deux mots suivants par ligne : a, b, c.'))
        trace={}
        def no_model(*args): self.fail('Unnecessary LLM call')
        res,ok=free.solve('mock',q,[],1024,False,no_model,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(res,'rouge\nvert\nbleu')
        self.assertEqual(trace['model_calls'],0)

    def test_command_names(self):
        q='Donne des commandes PowerShell de diagnostic Active Directory.'
        for cmd in ['Test-DNS','Test-Ping','Get-SSRD','Reset-KerberosTicket','Get-ServantName','Resolve-ServantName','Test-NetConnection DC -Port 88 -Count 3','Get-NetRoute | Where-Object {$_.DestinationIP -eq "0.0.0.0"}']:
            self.assertTrue(c.command_issues(q,cmd),cmd)
        self.assertFalse(c.command_issues(q,'Resolve-DnsName -Type SRV -Name _ldap._tcp.dc._msdcs.DOMAINE\nTest-NetConnection DC -Port 88'))

    def test_factual(self):
        q="Active Directory : contrôleur de domaine répond au ping. Diagnostic. N'invente aucune commande, adresse ou information."
        self.assertTrue(c.factual_issues(q,'Serveur DNS 10.0.1.25'))
        self.assertTrue(c.factual_issues(q,'Le contrôleur de domaine est hors ligne.'))
        self.assertTrue(c.factual_issues(q,'Le ping confirme que le DNS fonctionne.'))
        self.assertFalse(c.factual_issues(q,'Le ping ne prouve pas que le DNS fonctionne.'))
        self.assertTrue(c.factual_issues('Explique RAID 1 et RPO','Disponibilité 100 %.'))
        self.assertTrue(c.command_issues('Docker diagnostic','docker inspect .NetworkSettings.NetworkMode'))
        self.assertTrue(c.issues('Réponse en 2 mots maximum.','un deux trois'))
    
    def test_assisted_repair(self):
        q='Écris une fonction Python is_ipv4(s) avec ipaddress.'
        calls=[]
        results=iter([(fenced('def is_ipv4(s):\n    return True'),'',False,'stop'),(fenced(c.IPV4_CODE),'',False,'stop')])
        def model(*args):calls.append(args);return next(results)
        trace={}
        answer,ok=free.solve('mock',q,[],1024,False,model,use_expert=False,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(len(calls),2)
        self.assertEqual(trace['model_calls'],2)
        self.assertTrue(trace['attempts'][0]['checks'])
        self.assertFalse(trace['attempts'][1]['checks'])
        self.assertIn('IPv4 functional check',calls[-1][1][0]['content'])
        self.assertTrue(all(x['passed'] for x in suite.functional({'prompt':q},answer)))

    def test_raw_no_retry(self):
        calls=[]
        def model(*args):calls.append(args);return (fenced('def is_ipv4(s):\n    return True'),'',False,'stop')
        q='Écris une fonction Python is_ipv4(s) avec ipaddress.'
        _,ok=free.solve('mock',q,[],1600,False,model,mode='free')
        self.assertFalse(ok)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][1],[{'role':'user','content':q}])

def run():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TitanTests))
    if not result.wasSuccessful(): raise SystemExit(1)

if __name__=='__main__':run()
