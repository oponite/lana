"""Shared output domain and independent synthetic ground truth; no model code."""
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SEEDS = dict(data=1729, training=2718, evaluation=31415)
NAMES = ('Alice Bob Olivia James Ava Liam Emma Noah Sophia Lucas Mia Mason Amelia Ethan Harper Logan Evelyn Oliver Abigail Elijah Emily Aiden Ella Jacob Elizabeth Michael Camila Benjamin Luna William Sofia Alexander Avery Daniel Mila Henry Aria Jackson Scarlett Sebastian Penelope Jack Layla Owen Chloe Samuel Victoria Matthew Madison Joseph Eleanor Levi Grace David Nora Wyatt Riley John Zoey Luke Hannah Gabriel Hazel Isaac Violet').split()
OBJECTS = 'book letter cup ball toy box bag key hat coat pen map coin ring apple pear cake bread drum flute bell brush plate bowl'.split()
PROPERTIES = 'red blue green small large old new bright'.split()
LEXICON = dict(names=NAMES, objects=OBJECTS, properties=PROPERTIES)
PREDICATES = ['GIVE', 'SHOW', 'TAKE', 'SLEEP', 'RAIN']
VERBS = ['gave', 'showed', 'took', 'slept', 'rained']
OUTPUTS = ['read', 'kept', 'inspected', 'admired', 'used', 'returned', 'rested', 'waited', 'cleared', 'rained']
# Every system predicts (event class, agent ID including null, theme ID including null).
DOMAIN = (10, len(NAMES)+1, len(OBJECTS)+1)
EPSILON = 1e-6

def tokenize(text):
    return re.findall(r'[A-Za-z]+|\.', text)

def event(rng, compositional=False):
    while True:
        p = rng.randrange(5 if not compositional else 4)
        a, b = rng.sample(NAMES, 2)
        x = rng.choice(OBJECTS)
        if p == 4: a = b = x = ''
        if p == 3: b = x = ''
        if p == 2: b = ''
        key = (p, a, b, x)
        held = int(hashlib.sha256(json.dumps(key).encode()).hexdigest()[:8], 16) % 5 == 0
        if held == compositional: break
    prop = rng.choice(PROPERTIES + ['']) if p < 3 else ''
    return dict(p=p, a=a, b=b, x=x, prop=prop)

def surface(e):
    p, a, b, x, prop = (e[k] for k in ('p', 'a', 'b', 'x', 'prop'))
    if p == 4: return 'It rained.'
    if p == 3: return f'{a} slept.'
    noun = f'{prop} {x}' if prop else x
    if p == 2: return f'{a} took a {noun}.'
    return f'{a} {VERBS[p]} {b} a {noun}.'

def oracle(events):
    nodes, edges, ids = [], [], []
    def intern(kind, label):
        node = [kind, label]
        if node not in nodes: nodes.append(node)
        return nodes.index(node)
    for e in events:
        idx = len(nodes); nodes.append([1, PREDICATES[e['p']]])
        if ids: edges.append([ids[-1], 5, idx])
        ids.append(idx)
        for role, key in enumerate(('a', 'b', 'x', 'prop'), 1):
            if e[key]: edges.append([idx, role, intern(2 if role == 4 else 0, e[key])])
    return dict(nodes=nodes, edges=edges, events=ids, status='ok')

def binding(e):
    actor = e['b'] if e['p'] < 2 else e['a']
    return (NAMES.index(actor)+1 if actor else 0, OBJECTS.index(e['x'])+1 if e['x'] else 0)

def key(e): return f"{PREDICATES[e['p']]}:{'red' if e['prop']=='red' else 'plain'}"

def sample_label(e, rng):
    # Two genuinely possible event types; red reverses preference.
    options = [(0,1), (2,3), (4,5), (6,7), (8,9)][e['p']]
    return options[0 if rng.random() < (0.25 if e['prop']=='red' else 0.75) else 1]

def template(events):
    # Remove all names, objects and adjective identities; retain clause structure.
    return tuple((e["p"],bool(e["prop"])) for e in events)

def generate():
    rng = random.Random(SEEDS['data']); seen = set(); data = {}
    partitions = {"train":set(range(7)),"validation":{7},"id_test":{8},"compositional_test":{9}}
    for split, size in [('train',10000), ('validation',1000), ('id_test',1000), ('compositional_test',1000)]:
        rows = []
        while len(rows) < size:
            target = event(rng, split == 'compositional_test')
            # Shared participants arise naturally across context and target clauses.
            context = [event(rng) for _ in range(rng.randrange(1,4))]
            # All contexts remain in the training key partition.
            events = context + [target]
            template_bucket = int(hashlib.sha256(json.dumps(template(events)).encode()).hexdigest()[:8],16)%10
            if template_bucket not in partitions[split]: continue
            text = ' '.join(map(surface, events))
            if text in seen: continue
            seen.add(text)
            y = sample_label(target, rng)
            rows.append(dict(id=f'{split}:{len(rows)}', text=text, label=y,
                             target=[y,*binding(target)], graph=oracle(events), key=key(target), events=events))
        data[split] = rows
        (ROOT/'data'/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    vocab = sorted({w for r in data['train'] for w in tokenize(r['text'])})
    assert set(NAMES + OBJECTS + PROPERTIES).issubset(vocab)
    for split in data.values():
        assert all(set(tokenize(r['text'])).issubset(vocab) for r in split)
    train_keys = {tuple(e[k] for k in ('p','a','b','x')) for r in data['train'] for e in r['events']}
    assert all(tuple(r['events'][-1][k] for k in ('p','a','b','x')) not in train_keys for r in data['compositional_test'])
    templates = {split:set(template(r["events"]) for r in rows) for split,rows in data.items()}
    for a in templates:
        for b in templates:
            if a!=b: assert templates[a].isdisjoint(templates[b])
    manifest = dict(template_counts={k:len(v) for k,v in templates.items()},seeds=SEEDS, sizes={k:len(v) for k,v in data.items()}, vocabulary=vocab,
                    hashes={k:hashlib.sha256((ROOT/'data'/f'{k}.jsonl').read_bytes()).hexdigest() for k in data},
                    split_rule='SHA256(predicate,agent,recipient,theme) modulo 5; partition 0 reserved for compositional targets; globally unique raw inputs; disjoint full input abstract templates by SHA256 modulo 10; primitive clause grammar shared')
    (ROOT/'data'/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return data

def render(target):
    label, a, x = map(int, target)
    subject = NAMES[a-1] if a else 'It'
    return f'{subject} {OUTPUTS[label]}' + (f' the {OBJECTS[x-1]}' if x else '') + '.'
