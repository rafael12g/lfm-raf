import unittest, astra, free, contracts, quality, re
AD = """Un poste Windows ne rejoint plus le domaine Active Directory après changement de VLAN. Le DC répond au ping.
1. Identifie trois causes probables.
2. Propose cinq commandes de diagnostic.
3. Interprète chaque résultat.
4. Explique SRV et Kerberos.
5. Correction minimale respectant la segmentation."""
MIX=AD+"""
6. Écris une fonction Python is_ipv4(s) utilisant uniquement la bibliothèque standard, qui accepte exclusivement les adresses IPv4 et rejette les IPv6.
Réponds en français, en 400 mots maximum."""
class AstraTests(unittest.TestCase):
    def no_call(self,*args):self.fail('No extra generative call expected')
    def test_ad_workflow(self):
        trace={}
        reply,ok=free.solve('mock',AD,[],1024,False,call=self.no_call,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(trace['model_calls'],0)
        self.assertEqual(trace['route'],'expert-ad-join')
        for cmd in ('Get-DnsClientServerAddress','Resolve-DnsName','nltest /dsgetdc:','Test-NetConnection','w32tm /query /status'):
            self.assertIn(cmd,reply)
        self.assertFalse(re.findall(r'(?:\d{1,3}\.){3}\d{1,3}',reply))
        self.assertIn('refus par défaut',reply)
    def test_independent_composition(self):
        trace={}
        ans,ok=free.solve('mock',MIX,[],1024,False,call=self.no_call,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(trace['route'],'expert-ad-ipv4')
        self.assertTrue(all(c.passed for c in contracts.ipv4_checks(ans)))
        self.assertLessEqual(len(ans.split()),400)
    def test_no_incorrect_routes(self):
        for q in ('Explique Kerberos et AD.','Windows VLAN : script Python de jonction Active Directory et diagnostic.',
                  'Poste Windows Active Directory VLAN : joindre le domaine. Donne trois commandes de diagnostic.',
                  AD+'\nRéponds en 30 mots maximum.'):
            self.assertIsNone(astra.composable(q),q)
    def test_compact_context(self):
        cards=quality.retrieve('Active Directory DNS Kerberos VLAN')
        s=astra.compact_notes('Active Directory DNS Kerberos VLAN',cards)
        self.assertLessEqual(len(s),1502)
        for c in cards:
            self.assertIn('['+c['id']+']',s)
    def test_raw_no_override(self):
        trace={}
        ans,ok=free.solve('mock',MIX,[],1024,False,call=lambda *a:('réponse','',False,'stop'),mode='free',trace=trace)
        self.assertEqual(trace['model_calls'],1)
        self.assertFalse(trace['expert_used'])
    def test_new_variants(self):
        for q in ('Un client Windows ne peut plus joindre Active Directory après déplacement de sous-réseau. Diagnostic et cinq commandes.',
                  'Après migration de VLAN, Windows ne peut rejoindre le domaine. Le contrôleur de domaine répond. Quelles causes et commandes de diagnostic ?'):
            self.assertIsNotNone(astra.ad_join(q))
    def test_vlsm_program(self):
        from vlsm_code import allocate_vlsm
        q="Écris un script Python utilisant uniquement la bibliothèque standard qui prend un réseau IPv4 en CIDR et des besoins en hôtes, calcule les sous-réseaux VLSM, masques, plages et broadcasts. Teste avec 192.168.10.0/24 et 100, 50, 25, 10 machines."
        trace={}
        reply,ok=free.solve('mock',q,[],1024,False,call=self.no_call,trace=trace)
        self.assertTrue(ok)
        self.assertEqual(trace['route'],'expert-vlsm-code')
        self.assertIn('192.168.10.224/28',reply)
        r=allocate_vlsm('192.168.10.0/24',[100,50,25,10])
        self.assertEqual([str(x['network']) for x in r],['192.168.10.0/25','192.168.10.128/26','192.168.10.192/27','192.168.10.224/28'])
        for i,x in enumerate(r):
            self.assertGreaterEqual(x['network'].num_addresses-2,x['hosts'])
            self.assertTrue(all(not x['network'].overlaps(y['network']) for y in r[i+1:]))
        with self.assertRaises(ValueError):allocate_vlsm('192.168.10.0/24',[200,100])
        with self.assertRaises(ValueError):allocate_vlsm('192.168.10.0/24',[0])
        self.assertIsNone(astra.vlsm_program(q+' Sans ipaddress.'))
def run():
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AstraTests))
    if not r.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':run()
