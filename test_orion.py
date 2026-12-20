"""Regression tests for the large trained auxiliary encoder integration."""
import json, os, unittest
from pathlib import Path
import quality, encoder_router, free

ROOT=Path(__file__).resolve().parent
ENC=ROOT/'training'/'encoder'
class OrionTests(unittest.TestCase):
    def test_training_evidence(self):
        d=json.loads((ENC/'train_report.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(d['trainable_parameters'],30_000_000)
        self.assertGreaterEqual(d['changed_parameters'],30_000_000)
        self.assertGreaterEqual(d['nonzero_grad_parameters_first_three_batches'],30_000_000)
        self.assertGreater(d['train_rows'],d['dev_rows'])
        self.assertTrue(d['history'])
        self.assertLessEqual(d['trainable_parameters'],300_000_000)

    def test_artifacts(self):
        cfg=json.loads((ENC/'inference.json').read_text())
        self.assertEqual(len(cfg['labels']),25)
        if os.getenv('LFM_RAF_SOURCE_ONLY')=='1' and not (ENC/'router.int8.onnx').exists():self.skipTest('Separate runtime assets not installed')
        self.assertTrue((ENC/'router.int8.onnx').stat().st_size>30_000_000)
        self.assertTrue((ENC/'tokenizer.json').is_file())
        self.assertTrue((ENC/'prototypes.npy').is_file())
        self.assertTrue((ENC/'eval_report.json').is_file())

    def test_lexical_priority(self):
        q='DNS nslookup timeout'
        cards,source=quality.retrieval_plan(q)
        self.assertEqual(cards,quality.lexical_retrieve(q))
        self.assertEqual(source,'lexical')

    def test_disable(self):
        prev=os.environ.get('ORION_DISABLE_ENCODER');os.environ['ORION_DISABLE_ENCODER']='1'
        try:
            q='Pourquoi un miroir de disques ne protège pas contre une suppression accidentelle ? Réponds en une phrase.'
            _,source=quality.retrieval_plan(q)
            self.assertEqual(source,'learned-fallback')
        finally:
            if prev is None:os.environ.pop('ORION_DISABLE_ENCODER',None)
            else:os.environ['ORION_DISABLE_ENCODER']=prev

    def test_optional_runtime(self):
        if encoder_router.status()!='actif (CPU int8)':self.skipTest('Optional ONNX runtime not installed or disabled')
        r=encoder_router.rank('Mon poste ne récupère pas de paramètres automatiques.')
        self.assertEqual(len(r),25)
        self.assertAlmostEqual(sum(x[1] for x in r),1.0,places=5)
        self.assertTrue(all(0<=p<=1 for _,p in r))
        self.assertEqual(len({n for n,_ in r}),25)

    def test_inference_report_reproducibility(self):
        if encoder_router.status()!='actif (CPU int8)':self.skipTest('Optional ONNX runtime not installed or disabled')
        report=json.loads((ENC/'eval_report.json').read_text(encoding='utf-8'))
        examples=report['test']['orion']['cases']
        # Re-evaluate only a deterministic subset for startup self-test time.
        for r in examples[::7]:
            got=[c['id'] for c in quality.retrieve(r['prompt'])]
            self.assertEqual(got,r['selected'],r['prompt'])

    def test_trace_cached(self):
        q='Le poste ne reçoit pas automatiquement ses paramètres de réseau.'
        before=quality._retrieval_plan.cache_info().hits
        cards,src=quality.retrieval_plan(q)
        quality.evidence(q)
        self.assertGreater(quality._retrieval_plan.cache_info().hits,before)

def run():
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OrionTests))
    if not r.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':run()
