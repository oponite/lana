"""Trivial lexical conditional-frequency comparator with fixed positional copying."""
from collections import defaultdict
import numpy as np
from contract import NAMES, OBJECTS, VERBS, PREDICATES, EPSILON, tokenize

def extract(text):
    words = [c.strip().split() for c in text.split('.') if c.strip()][-1]
    p = VERBS.index(words[1]); actor = ''; theme = ''
    if p < 2: actor, theme = words[2], words[-1]
    if p == 2: actor, theme = words[0], words[-1]
    if p == 3: actor = words[0]
    return f"{PREDICATES[p]}:{'red' if 'red' in words else 'plain'}", actor, theme

class Frequency:
    def fit(self,rows):
        self.counts = defaultdict(lambda:np.full(10,0.5))
        for r in rows: self.counts[extract(r['text'])[0]][r['label']]+=1
    def predict(self,rows):
        out=[]
        for r in rows:
            k,a,x=extract(r['text']); c=self.counts[k]
            out.append(dict(probabilities=(c/c.sum()).tolist(),label=int(c.argmax()),actor=a,theme=x))
        return out
