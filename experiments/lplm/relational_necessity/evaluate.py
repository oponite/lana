"""Common finite tuple scoring, pair statistics and seed-paired confidence intervals."""
import math
from collections import defaultdict
import numpy as np
from contract import DOMAIN


def score(rows, predictions, laws):
    targets = np.array([r['target'] for r in rows]); pred = np.array(predictions)
    exact = (targets == pred).all(1); binding = (targets[:,1:] == pred[:,1:]).all(1)
    nll = []
    for r, ps in zip(rows, laws):
        mass = math.prod(float(ps[j][y]) for j,y in enumerate(r['target']))
        nll.append(-math.log((1-1e-6)*mass + 1e-6/math.prod(DOMAIN)))
    pairs = defaultdict(list)
    for i,r in enumerate(rows):
        if 'pair' in r: pairs[r['pair']].append(i)
    pair_exact = []; changes = []; unchanged = []
    for indices in pairs.values():
        assert len(indices) == 2
        i,j = indices
        pair_exact.append(bool(exact[i] and exact[j]))
        changes.append(bool(pred[i,1] == targets[i,1] and pred[j,1] == targets[j,1]))
        unchanged.append(bool(pred[i,1] == pred[j,1]))
    mean = lambda x: float(np.mean(x)) if len(x) else None
    return dict(n=len(rows), exact_accuracy=mean(exact), binding_accuracy=mean(binding),
                nll=mean(nll), pairs=len(pairs), pair_exact_accuracy=mean(pair_exact),
                correct_participant_change=mean(changes), unchanged_prediction_rate=mean(unchanged),
                swap_0_accuracy=mean([exact[i] for i,r in enumerate(rows) if r.get('swap') == 0]),
                swap_1_accuracy=mean([exact[i] for i,r in enumerate(rows) if r.get('swap') == 1]))


def paired_interval(differences):
    """Two-sided Student t interval over independent seed-level paired differences."""
    x = np.asarray(differences, dtype=float)
    assert len(x) == 5
    sd = float(x.std(ddof=1)); half = 2.7764451051977987*sd/math.sqrt(5)
    return dict(mean=float(x.mean()), sd=sd, low=float(x.mean()-half), high=float(x.mean()+half), n=5)
