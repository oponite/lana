"""Use the repository's existing persistent worker; all model semantics run in Lana."""
import os
import subprocess
import sys
import time
from contract import ROOT, REPO, LEXICON
sys.path.insert(0, str(REPO/'integrations/python/src'))
from lana_integrations.worker import WorkerRunner

BINARY = os.environ.get('LANA_BIN', str(REPO/'target/lana/bin/lana'))
BYTECODE = ROOT/'lana/main.labc'

def compile_lana():
    start = time.perf_counter()
    subprocess.run([BINARY,'compile',str(ROOT/'lana/main.lana'),'-o',str(BYTECODE),
                    '--compiler-memory-limit-mib','1024','--compiler-instruction-limit','unlimited'],check=True)
    return time.perf_counter()-start

class LPLM:
    def __init__(self):
        self.worker = WorkerRunner(BINARY, 600)
        self.model = None
        self.fallbacks = []
    def call(self, op, **fields):
        result = self.worker.run('run_labc', BYTECODE, dict(op=op,lexicon=LEXICON,**fields),
                                 memory_limit_mib=2048,instruction_limit=2000000000)
        if not result.get('ok'): raise RuntimeError(result)
        return result['result']
    def fit(self, rows):
        self.model = self.call('train',rows=[dict(text=r['text'],label=r['label']) for r in rows])
        return self.model
    def predict(self, rows, oracle=False):
        return self.call('predict', model=self.model, oracle=oracle,
                         rows=[dict(graph=r['graph']) if oracle else dict(text=r['text']) for r in rows])
    def close(self): self.worker.close()

    def hybrid_predict(self, rows, device):
        from gpu.relational import select_active
        graphs=self.call('parse_batch',rows=[dict(text=r['text']) for r in rows])
        if any(g['status']!='ok' for g in graphs):
            return self.predict(rows)
        try:
            compact=select_active(graphs,device)
        except (NotImplementedError, RuntimeError) as error:
            if not isinstance(error,NotImplementedError) and not any(s in str(error).lower() for s in ("not implemented", "not supported", "unsupported")):
                raise
            import warnings
            warnings.warn(f"{device} role selection unavailable; using CPU: {error}")
            self.fallbacks.append(dict(requested=device,executed="cpu",reason=str(error)))
            compact=select_active(graphs,"cpu")
        return self.call('predict',model=self.model,oracle=True,
                         rows=[dict(graph=g,full_graph=full) for g,full in zip(compact,graphs)])
