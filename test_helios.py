"""Regression and artifact checks for the genuine trained sparse MoE."""
import unittest,json,os
from pathlib import Path
from unittest.mock import patch
import moe_router,quality,encoder_router
from moe_config import GROUPS
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training/moe'
class HeliosTests(unittest.TestCase):
    def test_training_evidence(self):
        r=json.loads((OUT/'train_report.json').read_text())
        self.assertEqual(len(r['experts']),4)
        self.assertGreaterEqual(r['trained_parameters'],100_000_000)
        self.assertGreaterEqual(r['changed_parameters'],100_000_000)
        self.assertGreaterEqual(r['nonzero_grad_parameters'],100_000_000)
        self.assertEqual(sum(x['parameters'] for x in r['experts']),r['trained_parameters'])
        self.assertEqual(sum(x['changed_parameters'] for x in r['experts']),r['changed_parameters'])
        self.assertTrue(all(x['primary_train']>50 and len(x['history'])>=2 for x in r['experts']))
        self.assertEqual(len({x['checkpoint_sha256'] for x in r['experts']}),4)
    def test_architecture(self):
        d,g,w=moe_router.config()
        self.assertEqual(d['active_experts'],1)
        self.assertEqual(set(d['groups']),set(GROUPS))
        self.assertEqual(len(d['labels']),25)
        self.assertEqual(len(w),g['dimension']*4)
        if os.getenv('LFM_RAF_SOURCE_ONLY')=='1' and not (OUT/'network.int8.onnx').exists():self.skipTest('Separate runtime assets not installed')
        for group in GROUPS:
            self.assertGreater((OUT/(group+'.int8.onnx')).stat().st_size,30_000_000)
            self.assertTrue((OUT/(group+'.prototypes.npy')).is_file())
    def test_gate(self):
        if moe_router.config() is None:self.fail('gate model unavailable')
        group,p=moe_router.gate('Le routage IPv4 entre sous-réseaux et les adresses de passerelle.')
        self.assertIn(group,GROUPS)
        self.assertGreaterEqual(p,.25)
        self.assertLessEqual(p,1)
    def test_sparse_abstention(self):
        cfg,g,w=moe_router.config()
        with patch.object(moe_router,'config',return_value=({**cfg,'enabled':True,'gate_threshold':.2,'threshold':.5,'margin':.1},g,w)),patch.object(moe_router,'gate',return_value=('systems',.95)),patch.object(moe_router,'rank',return_value=[('other',.99),('linux',.01)]) as run:
            self.assertEqual(moe_router.try_route('test'),(None,'moe-abstain'))
            run.assert_called_once_with('test','systems')
    def test_no_second_encoder(self):
        q='Un exemple sans points d’ancrage pour ce test.'
        with patch.object(quality,'lexical_retrieve',return_value=[]),patch('router.fallback',return_value=None),patch.object(moe_router,'try_route',return_value=('ad','moe-enterprise')),patch.object(encoder_router,'fallback',side_effect=AssertionError('second encoder')):
            ids,src=quality._retrieval_plan(q,False,False,False)
            self.assertEqual(ids,('ad',));self.assertEqual(src,'moe-enterprise')
    def test_legacy_and_disabled(self):
        q='DNS nslookup timeout'
        self.assertEqual(quality.retrieval_plan(q)[1],'lexical')
        with patch.dict(os.environ,{'HELIOS_DISABLE_MOE':'1'}):
            self.assertIsNone(moe_router.try_route(q))
    def test_runtime_reproduces_report(self):
        if moe_router.status()!='actif (CPU, top-1)':self.skipTest('MoE optional/disabled')
        report=json.loads((OUT/'eval_report.json').read_text(encoding='utf-8'))
        # Exact branch/selection, not mere presence of keywords.
        for r in report['test']['helios']['cases'][::5]:
            got,src=quality.retrieval_plan(r['prompt'])
            self.assertEqual([x['id'] for x in got],r['selected'],r['prompt'])
            self.assertEqual(src,r['source'])
def run():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(HeliosTests))
    if not result.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':run()
