"""Reuse the Lana learner/parser and existing one-block Transformer unchanged."""
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from bridge import BINARY, LPLM
from contract import DOMAIN, NAMES, OBJECTS, ROOT, LEXICON, render, tokenize
from baseline.transformer import Transformer, fit
from relational_necessity.data import SEEDS

SOURCE = ROOT/'relational_necessity/model.lana'
BYTECODE = SOURCE.with_suffix('.labc')

def compile_model():
    subprocess.run([BINARY, 'compile', str(SOURCE), '-o', str(BYTECODE),
                    '--compiler-memory-limit-mib', '1024',
                    '--compiler-instruction-limit', 'unlimited'], check=True)

class GraphModel(LPLM):
    def __init__(self, ablated=False):
        super().__init__(); self.ablated = ablated
    def call(self, op, **fields):
        result = self.worker.run('run_labc', BYTECODE,
                                 dict(op=op, lexicon=LEXICON, oracle=False,
                                      ablate=self.ablated, **fields),
                                 memory_limit_mib=2048, instruction_limit=2000000000)
        if not result.get('ok'): raise RuntimeError(result)
        return result['result']
    def fit(self, rows):
        # Text, label and independent corruption bits only; oracle labels stay outside.
        self.model = self.call('train', rows=[dict(text=r['text'], label=r['label'], flips=r['flips']) for r in rows])
    def raw(self, rows, oracle=False, perturb=None):
        payload = [dict(graph=r['graph'], flips=r['flips']) if oracle
                   else dict(text=r['text'], flips=r['flips']) for r in rows]
        return self.request('predict', payload, oracle, self.ablated if perturb is None else perturb, model=self.model)
    def request(self, op, rows, oracle=False, ablate=False, **kw):
        result = self.worker.run('run_labc', BYTECODE,
                dict(op=op, rows=rows, lexicon=LEXICON, oracle=oracle, ablate=ablate, **kw),
                memory_limit_mib=2048, instruction_limit=2000000000)
        if not result.get('ok'): raise RuntimeError(result)
        return result['result']
    def predict(self, rows, oracle=False, perturb=None):
        out = self.raw(rows, oracle, perturb); predictions = []; laws = []
        for r in out:
            p = [np.zeros(n) for n in DOMAIN]
            if r['status'] == 'predicted':
                target = [r['label'], NAMES.index(r['actor'])+1 if r['actor'] else 0,
                          OBJECTS.index(r['theme'])+1 if r['theme'] else 0]
                p[0] = np.array(r['probabilities']); p[1][target[1]] = 1; p[2][target[2]] = 1
            else: target = [-1, -1, -1]
            predictions.append(target); laws.append(p)
        return predictions, laws
    def queries(self, rows, oracle=False, ablate=False):
        return self.request('query', [dict(graph=r['graph'], flips=r['flips'],
                            start=r['start'], theme=r['theme'], depth=r['depth']) if oracle
                            else dict(text=r['text'], flips=r['flips'], start=r['start'],
                                      theme=r['theme'], depth=r['depth']) for r in rows], oracle, ablate)

class Lexical:
    """Multinomial bag-of-words Naive Bayes, three categorical output heads."""
    def fit(self, rows):
        self.vocab = sorted({w for r in rows for w in tokenize(r['text'])})
        self.index = {w:i for i,w in enumerate(self.vocab)}
        self.counts = [np.ones((n, len(self.vocab))) for n in DOMAIN]
        self.priors = [np.ones(n) for n in DOMAIN]
        for r in rows:
            counts = Counter(tokenize(r['text']))
            for j, y in enumerate(r['target']):
                self.priors[j][y] += 1
                for w, c in counts.items(): self.counts[j][y, self.index[w]] += c
        self.weights = [np.log(c/c.sum(1, keepdims=True)) for c in self.counts]
        self.bias = [np.log(p/p.sum()) for p in self.priors]
    def predict(self, rows):
        predictions = []; laws = []
        for r in rows:
            counts = Counter(tokenize(r['text'])); x = np.zeros(len(self.vocab))
            for w,c in counts.items():
                if w in self.index: x[self.index[w]] = c
            ps = []
            for weights, bias in zip(self.weights, self.bias):
                scores = weights@x+bias; scores -= scores.max()
                p = np.exp(scores); ps.append(p/p.sum())
            predictions.append([int(p.argmax()) for p in ps]); laws.append(ps)
        return predictions, laws

class Positional:
    """Learn last-clause verb-conditioned copy slots from supervised tuples.

    No role grammar or graph: candidate positions are scored by training agreement.
    The last-clause prior matches the existing LPLM's active-event prior.
    """
    def fit(self, rows):
        self.labels = defaultdict(lambda: np.full(10, .5))
        self.slots = defaultdict(Counter)
        for r in rows:
            words = r['text'].split('.')[-2].split(); key = words[1]
            self.labels[key][r['target'][0]] += 1
            for j, vocabulary in [(1, NAMES), (2, OBJECTS)]:
                value = vocabulary[r['target'][j]-1]
                for slot in list(range(len(words))) + list(range(-1, -len(words)-1, -1)):
                    if words[slot] == value: self.slots[key,j][slot] += 1
        self.selected = {k: c.most_common(1)[0][0] for k,c in self.slots.items()}
    def predict(self, rows):
        predictions = []; laws = []
        for r in rows:
            words = r['text'].split('.')[-2].split(); key = words[1] if len(words)>1 else ''
            c = self.labels.get(key, np.full(10,.5)); p0 = c/c.sum()
            ps = [p0]; t = [int(p0.argmax())]
            for j, vocabulary in [(1, NAMES), (2, OBJECTS)]:
                slot = self.selected.get((key,j), len(words))
                word = words[slot] if -len(words) <= slot < len(words) else ''
                value = vocabulary.index(word)+1 if word in vocabulary else 0
                p = np.zeros(DOMAIN[j]); p[value] = 1; ps.append(p); t.append(value)
            predictions.append(t); laws.append(ps)
        return predictions, laws

class Dense:
    def __init__(self, vocabulary, seed):
        torch.manual_seed(seed); self.model = Transformer(vocabulary)
    def fit(self, rows, validation, epochs, seed):
        from contract import SEEDS as training_seeds
        saved = training_seeds['training']; training_seeds['training'] = seed
        try: return fit(self.model, rows, validation, epochs=epochs)
        finally: training_seeds['training'] = saved
    def predict(self, rows):
        predictions = []; laws = []
        for start in range(0, len(rows), 128):
            batch = rows[start:start+128]
            supported = [all(w in self.model.vocabulary for w in tokenize(r['text'])) for r in batch]
            valid = [r for r,ok in zip(batch,supported) if ok]
            if valid:
                probabilities, targets, _ = self.model.predict(valid)
            i = 0
            for ok in supported:
                if ok:
                    predictions.append(targets[i]); laws.append([p[i].numpy() for p in probabilities]); i += 1
                else:
                    predictions.append([-1,-1,-1]); laws.append([np.zeros(n) for n in DOMAIN])
        return predictions, laws
