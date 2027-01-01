import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from bridge import LPLM, compile_lana
from contract import LEXICON, NAMES, OBJECTS, generate, oracle, render, DOMAIN, ROOT, template
from gpu.relational import backends, graph_workload, numpy_reach, reach
from baseline.transformer import Transformer, sync

class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_lana(); cls.lplm=LPLM(); cls.data=generate()
        cls.lplm.fit(cls.data['train'][:100])
    @classmethod
    def tearDownClass(cls): cls.lplm.close()
    def parse(self,text): return self.lplm.call('parse',text=text)
    def ops(self,g,**kw):
        return self.lplm.call('graph_ops',graph=g,predicate='GIVE',patterns=kw.get('patterns',[[2,'who'],[3,'what']]),
                              starts=[g['events'][0]],role=5,depth=1,query=kw.get('query','RECEIVED'))
    def test_extraction_graph_serialization_shared_identity(self):
        g=self.parse('Alice gave Bob a red book. Bob took a book.')
        self.assertEqual(len(g['events']),2)
        self.assertEqual(g['nodes'].count([0,'Bob']),1)
        self.assertIn([2,'red'],g['nodes'])
        e=[dict(p=0,a='Alice',b='Bob',x='book',prop='red'),dict(p=2,a='Bob',b='',x='book',prop='')]
        self.assertEqual(g,oracle(e))
    def test_arity_and_unsupported(self):
        self.assertEqual(self.parse('It rained. Alice slept.')['status'],'ok')
        for text in ['Alice gave Bob.','Alice saw Bob.','She gave him a book.','Alice slept','Alice gave Bob a book and a cup.','Alice gave Bob a purple book.','']:
            self.assertEqual(self.parse(text)['status'],'unsupported',text)
    def test_sound_rule_binding_traversal(self):
        g=self.parse('Alice gave Bob a book. Bob slept.')
        out=self.ops(g)
        self.assertEqual(out['traversal'],[g['events'][1]])
        self.assertEqual(out['matches'][0]['bindings'],{'who':'Bob','what':'book'})
        conclusion=out['query']['conclusions'][0]
        self.assertEqual(conclusion['arguments'],['Bob','book'])
        self.assertEqual(conclusion['support'],[0,1,2])
        self.assertEqual(self.ops(g,query='READ')['query']['status'],'unsupported')
        self.assertEqual(self.ops(self.parse('Alice showed Bob a book.'))['query']['status'],'missing')
        self.assertEqual(self.ops(g,patterns=[[1,'x'],[2,'x']])['matches'],[])
    def test_ambiguous_missing(self):
        g=self.parse('Alice gave Bob a book.')
        g['edges'].append([0,2,1])
        r=self.lplm.predict([dict(graph=g)],oracle=True)[0]
        self.assertEqual(r['status'],'ambiguous')
        self.assertEqual(self.ops(g)['query']['status'],'ambiguous')
        g=self.parse('Alice gave Bob a book.');g['edges']=[e for e in g['edges'] if e[1]!=3]
        self.assertEqual(self.lplm.predict([dict(graph=g)],oracle=True)[0]['status'],'missing')
    def test_normalization_replay_uncertainty_generation(self):
        rows=self.data['id_test'][:25]
        a=self.lplm.predict(rows);b=self.lplm.predict(rows,oracle=True)
        self.assertEqual(a,b)
        self.assertEqual(a,self.lplm.predict(rows))
        for r in a:
            self.assertAlmostEqual(sum(r['probabilities']),1)
            self.assertGreater(min(r['probabilities']),0)
            self.assertEqual(r['status'],'predicted')
            t=[r['label'],NAMES.index(r['actor'])+1 if r['actor'] else 0,OBJECTS.index(r['theme'])+1 if r['theme'] else 0]
            self.assertEqual(r['sentence'],render(t))
            for c in r['derived']:
                self.assertEqual(c['status'],'entailed');self.assertTrue(c['support'])
    def test_compositional_bindings(self):
        for row,p in zip(self.data['compositional_test'][:30],self.lplm.predict(self.data['compositional_test'][:30])):
            a=NAMES.index(p['actor'])+1 if p['actor'] else 0
            x=OBJECTS.index(p['theme'])+1 if p['theme'] else 0
            self.assertEqual([a,x],row['target'][1:])
    def test_gpu_reference_equivalence(self):
        for n,degree,depth,batch in [(100,2,1,1),(100,8,4,16),(1000,2,8,16)]:
            edges=graph_workload(n,degree);starts=np.arange(batch)%n
            reference=numpy_reach(edges,starts,n,depth)
            for device in backends():
                actual=reach(torch.tensor(edges,device=device),torch.tensor(starts,device=device),n,depth)
                np.testing.assert_array_equal(reference,actual.cpu().numpy())
    def test_hybrid_end_to_end_equivalence(self):
        rows=self.data["id_test"][:32]
        reference=self.lplm.predict(rows)
        for device in backends():
            self.assertEqual(reference,self.lplm.hybrid_predict(rows,device))

    def test_malformed_graph_rejected(self):
        g=self.parse("Alice gave Bob a book.");g["edges"][0][2]=999
        with self.assertRaises(RuntimeError):self.lplm.predict([dict(graph=g)],oracle=True)

    def test_scaling_lengths(self):
        from run import valid_length_row
        from contract import tokenize
        for length in [16,32,64,128,256]:
            row=valid_length_row(length)
            self.assertEqual(len(tokenize(row['text'])),length)
            self.assertEqual(self.parse(row['text']),row['graph'])

    def test_split_no_template_or_pair_leakage(self):
        keys={s:{template(r['events']) for r in rs} for s,rs in self.data.items()}
        texts={s:{r['text'] for r in rs} for s,rs in self.data.items()}
        for a in keys:
            for b in keys:
                if a!=b:
                    self.assertTrue(keys[a].isdisjoint(keys[b]))
                    self.assertTrue(texts[a].isdisjoint(texts[b]))

    def test_gpu_unsupported_cpu_fallback(self):
        from gpu.relational import select_active
        rows=self.data['id_test'][:2]
        def selection(graphs,device):
            if device!='cpu':raise NotImplementedError('unsupported test backend')
            return select_active(graphs,'cpu')
        with patch('gpu.relational.select_active',side_effect=selection),self.assertWarns(UserWarning):
            actual=self.lplm.hybrid_predict(rows,'mps')
        self.assertEqual(actual,self.lplm.predict(rows))
        self.assertEqual(self.lplm.fallbacks[-1]['executed'],'cpu')
        self.lplm.fallbacks.clear()

    def test_lana_tensor_traversal_parity(self):
        edges=graph_workload(100,3)
        g=dict(nodes=[[1,'E'] for _ in range(100)],edges=edges.tolist(),events=list(range(100)),status='ok')
        r=self.lplm.call('graph_ops',graph=g,predicate='GIVE',patterns=[],starts=[0],role=5,depth=4,query='RECEIVED')
        self.assertEqual(sorted(r['traversal']),np.flatnonzero(numpy_reach(edges,[0],100,4)[0]).tolist())

    def test_invalid_model_rejected(self):
        saved=copy.deepcopy(self.lplm.model)
        try:
            next(iter(self.lplm.model['counts'].values()))[0]=-1
            with self.assertRaises(RuntimeError):self.lplm.predict(self.data['id_test'][:1])
        finally:self.lplm.model=saved

    def test_hybrid_provenance_tamper_rejected(self):
        from gpu.relational import select_active
        row=self.data['id_test'][0]
        g=copy.deepcopy(row['graph']);selected=select_active([g],'cpu')[0]
        if selected['edges']:
            selected['edge_ids'][0]=len(g['edges'])+1
            with self.assertRaises(RuntimeError):
                self.lplm.call('predict',model=self.lplm.model,oracle=True,rows=[dict(graph=selected,full_graph=g)])

    def test_learns_counts_and_unseen_copying(self):
        saved=copy.deepcopy(self.lplm.model)
        try:
            self.lplm.fit([dict(text='Alice gave Bob a book.',label=y) for y in [0,0,1]])
            p=self.lplm.predict([dict(text='Olivia gave James a book.')])[0]
            self.assertAlmostEqual(p['probabilities'][0],2.5/8)
            self.assertAlmostEqual(p['probabilities'][1],1.5/8)
            self.assertEqual(p['actor'],'James')
            self.assertEqual(p['sentence'],'James read the book.')
        finally:self.lplm.model=saved

    def test_empty_role_graph_hybrid(self):
        row=dict(text='It rained.')
        for device in backends():
            self.assertEqual(self.lplm.predict([row]),self.lplm.hybrid_predict([row],device))

    def test_device_events_complete(self):
        from benchmarks.measure import device_timed
        for device in backends()[1:]:
            x=torch.ones(100,device=device)
            timing=device_timed(lambda:x*x,device,2)
            if 'device_event_unavailable' in timing:
                self.assertIn('not recorded after',timing['device_event_unavailable'])
            else:self.assertGreaterEqual(timing['device_event_median_ms'],0)

    def test_transformer_validation_selection_replay(self):
        from baseline.transformer import fit
        vocab=__import__('json').loads((ROOT/'data/manifest.json').read_text())['vocabulary']
        states=[]
        for _ in range(2):
            torch.manual_seed(2718);model=Transformer(vocab)
            result=fit(model,self.data['train'][:32],self.data['validation'][:16],epochs=3)
            expected=max(result['history'],key=lambda r:r['validation_accuracy'])
            self.assertEqual(result['selected_epoch'],expected['epoch'])
            _,predictions,_=model.predict(self.data['validation'][:16])
            actual=sum(t==r['target'] for t,r in zip(predictions,self.data['validation'][:16]))/16
            self.assertEqual(actual,expected['validation_accuracy'])
            states.append(model.state_dict())
        for name in states[0]:torch.testing.assert_close(states[0][name],states[1][name],rtol=0,atol=0)

    def test_transformer_one_block_and_gpu(self):
        vocab=__import__('json').loads((ROOT/'data/manifest.json').read_text())['vocabulary']
        torch.manual_seed(2718);m=Transformer(vocab).eval()
        rows=self.data['id_test'][:8];cpu=m.predict(rows)
        self.assertEqual([p.shape[1] for p in cpu[0]],list(DOMAIN))
        for device in backends()[1:]:
            p=m.to(device).predict(rows,device)
            for a,b in zip(cpu[0],p[0]): torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
        self.assertEqual(sum(isinstance(x,torch.nn.MultiheadAttention) for x in m.modules()),1)

if __name__=='__main__':unittest.main(verbosity=2)
