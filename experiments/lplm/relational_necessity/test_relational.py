import copy
import unittest
from collections import Counter, defaultdict
import numpy as np
from contract import tokenize, NAMES
from relational_necessity.data import generate, audit, ablate, row, transfer, digest
from relational_necessity.models import GraphModel, Lexical, Positional, Dense, compile_model
from relational_necessity.evaluate import score, paired_interval

class RelationalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate(101); compile_model(); cls.model = GraphModel()
        cls.model.fit(cls.data['train'][:128])
    @classmethod
    def tearDownClass(cls): cls.model.close()
    def test_balancing_and_compositional_holdout(self):
        audit(self.data)
        for split in ['train','validation','role','compositional']:
            for p in [0,1]:
                for position in [0,2]:
                    c = Counter(r['text'].split('.')[-2].split()[position] for r in self.data[split]
                                if r['events'][-1]['p'] == p)
                    self.assertEqual(len(set(c.values())),1)
    def test_matched_swaps(self):
        pairs = defaultdict(list)
        for r in self.data['role']: pairs[r['pair']].append(r)
        self.assertGreaterEqual(len(pairs),1000)
        for a,b in pairs.values():
            self.assertEqual(Counter(tokenize(a['text'])),Counter(tokenize(b['text'])))
            self.assertNotEqual(a['target'][1],b['target'][1])
            self.assertEqual(a['target'][::2],b['target'][::2])
    def test_reproducibility(self):
        self.assertEqual(digest(self.data),digest(generate(101)))
        self.assertNotEqual(digest(self.data),digest(generate(211)))
    def test_ablation_preserves_nonsemantic_structure(self):
        rows = self.data['role'][:100]
        for r in rows:
            g = r['graph']; c = ablate(g,r['flips'])
            self.assertEqual(g['nodes'],c['nodes']); self.assertEqual(g['events'],c['events'])
            self.assertEqual([(e[0],e[2]) for e in g['edges']],[(e[0],e[2]) for e in c['edges']])
            self.assertEqual(Counter(e[1] for e in g['edges']),Counter(e[1] for e in c['edges']))
        parsed = self.model.request('parse',rows,ablate=True)
        self.assertEqual(parsed,[ablate(r['graph'],r['flips']) for r in rows])
    def test_variable_binding_and_oracle_parity(self):
        rows = self.data['compositional'][:64]
        a,_ = self.model.predict(rows); b,_ = self.model.predict(rows,oracle=True)
        self.assertEqual(a,b)
        self.assertEqual([p[1:] for p in a],[r['target'][1:] for r in rows])
        # Repeated variables must unify rather than match an arbitrary edge.
        from bridge import LPLM
        base = LPLM()
        try:
            g = rows[0]['graph']
            out = base.call('graph_ops',graph=g,predicate='GIVE',patterns=[[1,'x'],[2,'x']],
                            starts=[g['events'][0]],role=5,depth=1,query='RECEIVED')
            self.assertEqual(out['matches'],[])
        finally: base.close()
    def test_typed_queries_depth_and_distractors(self):
        for depth in [1,2,4,8]:
            rows = self.data[f'depth_{depth}'][:16]
            a = self.model.queries(rows); b = self.model.queries(rows,oracle=True)
            self.assertEqual(a,b)
            self.assertEqual([q['answer'] for q in a],[r['answer'] for r in rows])
            self.assertTrue(all(len(q['trace']) == depth for q in a))
    def test_query_rejects_wrong_predicate_theme_ambiguity_and_cycles(self):
        cases = [([transfer('Alice','Bob','book',1)], 'missing'),
                 ([transfer('Alice','Bob','cup')], 'missing'),
                 ([transfer('Alice','Bob','book'),transfer('Alice','Emma','book')], 'ambiguous'),
                 ([transfer('Alice','Bob','book'),transfer('Bob','Alice','book')], 'missing')]
        for events,status in cases:
            r = row(events,0,'Bob','book',101,start='Alice',theme='book',depth=3 if status=='missing' and len(events)>1 else 1)
            self.assertEqual(self.model.queries([r])[0]['status'],status)
    def test_unsupported_surface_forms_count_as_failures(self):
        rows = self.data['surface_probe']; out = self.model.raw(rows)
        self.assertTrue(all(p['status']=='unsupported' for p in out))
        pred,law = self.model.predict(rows)
        self.assertEqual(score(rows,pred,law)['exact_accuracy'],0)
        self.assertTrue(all(p['status']=='predicted' for p in self.model.raw(rows,oracle=True)))
    def test_raw_baselines_do_not_read_graph_or_targets(self):
        for model in [Lexical(),Positional()]:
            model.fit(self.data['train'])
            rows = self.data['role'][:64]; a,_ = model.predict(rows)
            b,_ = model.predict([{'text':r['text']} for r in rows])
            self.assertEqual(a,b)
        model = Positional(); model.fit(self.data['train'])
        pred,law = model.predict(self.data['compositional'])
        self.assertEqual(score(self.data['compositional'],pred,law)['exact_accuracy'],1)
    def test_seed_paired_interval(self):
        self.assertEqual(paired_interval([0]*5)['high'],0)
        self.assertLess(paired_interval([-1,0,1,0,0])['low'],0)
    def test_transformer_training_replay(self):
        import torch
        torch.set_num_threads(4)
        vocab = sorted({w for r in self.data['train'] for w in tokenize(r['text'])})
        states=[]
        for _ in range(2):
            m = Dense(vocab,101); m.fit(self.data['train'][:64],self.data['validation'][:32],2,101)
            states.append(m.model.state_dict())
        for k in states[0]: torch.testing.assert_close(states[0][k],states[1][k],rtol=0,atol=0)

if __name__ == '__main__': unittest.main(verbosity=2)
