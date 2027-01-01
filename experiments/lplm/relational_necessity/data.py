"""Independent, balanced ground truth. Models never consume events or targets at inference."""
import copy
import hashlib
import json
import random
from collections import Counter
from contract import NAMES, OBJECTS, oracle, surface, tokenize

SEEDS = [101, 211, 307, 401, 503]

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def transfer(a, b, x, p=0, prop=''):
    return dict(p=p, a=a, b=b, x=x, prop=prop)

def distractor(a, p):
    return dict(p=p, a=a if p == 3 else '', b='', x='', prop='')

def row(events, label, actor, item, seed, **fields):
    text = ' '.join(surface(e) for e in events)
    # Corruption is independent of labels: a seeded fair coin per transfer event.
    flips = [bool(int(digest([seed, text, i])[:8], 16) % 2) if e['p'] < 2 else False
             for i, e in enumerate(events)]
    return dict(text=text, events=events, graph=oracle(events), label=label,
                target=[label, NAMES.index(actor)+1, OBJECTS.index(item)+1],
                flips=flips, **fields)

def generate(seed):
    rng = random.Random(seed)
    names = rng.sample(NAMES, 16); objects = rng.sample(OBJECTS, 8)
    data = {}
    prefixes = {'train': [3, 4, 3, 4], 'validation': [4, 3, 4, 3],
                'role': [3, 3, 4, 4], 'compositional': [4, 4, 3, 3]}
    for split in prefixes:
        rows = []
        distances = [4, 5, 6] if split == 'compositional' else [1, 2, 3, 7]
        for d in distances:
            for i, a in enumerate(names):
                b = names[(i+d) % len(names)]
                for x in objects:
                    for p in [0, 1]:
                        for prop in ['', 'red']:
                            pair = f'{split}:{d}:{i}:{x}:{p}:{prop}'
                            for swap, (agent, recipient) in enumerate([(a, b), (b, a)]):
                                events = [distractor(names[(i+8) % 16], q) for q in prefixes[split]]
                                events.append(transfer(agent, recipient, x, p, prop))
                                rows.append(row(events, 0 if p == 0 else 2, recipient, x,
                                                seed, pair=pair, swap=swap, split=split))
        rng.shuffle(rows)
        data[split] = rows
    # Depth is the number of typed transfer joins, not the surface clause count.
    for depth in [1, 2, 4, 8]:
        rows = []
        for i in range(256):
            people = rng.sample(names, depth+3); x, other = rng.sample(objects, 2)
            events = [transfer(people[j], people[j+1], x) for j in range(depth)]
            events += [transfer(people[0], people[-1], x, 1),
                       transfer(people[0], people[-2], other)]
            rng.shuffle(events)
            rows.append(row(events, 0, people[depth], x, seed, depth=depth,
                            start=people[0], theme=x, answer=people[depth], split=f'depth_{depth}'))
        data[f'depth_{depth}'] = rows
    # Existing parser's rejected constructions remain in the denominator.
    probes = []
    for i in range(16):
        a, b = names[i], names[(i+1) % 16]; x = objects[i % 8]
        for text in [f'{b} was given a {x} by {a}.', f'{a} gave a {x} to {b}.']:
            r = row([transfer(a, b, x)], 0, b, x, seed, split='surface_probe')
            r['text'] = text
            probes.append(r)
    data['surface_probe'] = probes
    return data

def template(r):
    return tuple((e['p'], bool(e['prop'])) for e in r['events'])

def combination(e):
    return e['p'], e['a'], e['b'], e['x']

def audit(data):
    main = ['train', 'validation', 'role', 'compositional']
    texts = {s: {r['text'] for r in data[s]} for s in main}
    templates = {s: {template(r) for r in data[s]} for s in main}
    for s in main:
        assert len(texts[s]) == len(data[s])
        for t in main:
            if s != t:
                assert texts[s].isdisjoint(texts[t])
                assert templates[s].isdisjoint(templates[t])
        actors = Counter(r['target'][1] for r in data[s])
        assert len(set(actors.values())) == 1
        for p in [0, 1]:
            subset = [r for r in data[s] if r['events'][-1]['p'] == p]
            for field in ['a', 'b', 'x']:
                assert len(set(Counter(r['events'][-1][field] for r in subset).values())) == 1
    train_combinations = {combination(e) for r in data['train'] for e in r['events']}
    assert all(combination(r['events'][-1]) not in train_combinations for r in data['compositional'])
    vocab = {w for r in data['train'] for w in tokenize(r['text'])}
    for s in main:
        assert all(set(tokenize(r['text'])) <= vocab for r in data[s])
    return dict(sizes={s: len(rows) for s, rows in data.items()},
                hashes={s: digest(rows) for s, rows in data.items()},
                template_counts={s: len(templates[s]) for s in main})

def ablate(g, flips):
    g = copy.deepcopy(g)
    changed = {e for e, flip in zip(g['events'], flips) if flip}
    for edge in g['edges']:
        if edge[0] in changed and edge[1] in [1, 2]:
            edge[1] = 3-edge[1]
    return g
