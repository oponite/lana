"""Fresh-process inference memory control, including a shared dependency harness."""
import json
import resource
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import psutil
import torch
from contract import ROOT
from bridge import LPLM
from baseline.transformer import Transformer, sync
from benchmarks.measure import Memory

system,device=sys.argv[1:]
torch.set_num_threads(4)
with (ROOT/'data/id_test.jsonl').open() as stream:rows=[json.loads(next(stream)) for _ in range(128)]
baseline_rss=psutil.Process().memory_info().rss
with Memory(device) as memory:
    if system=='lplm':
        model=LPLM();model.model=json.loads((ROOT/'results/lplm_model.json').read_text())
        for _ in range(5):
            if device=='cpu':model.predict(rows)
            else:model.hybrid_predict(rows,device)
    else:
        state=torch.load(ROOT/'results/transformer.pt',weights_only=True)
        model=Transformer(state['vocabulary']);model.load_state_dict(state['state_dict']);model.to(device).eval()
        for _ in range(5):model.predict(rows,device);sync(device)
    time.sleep(.01)
usage=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(dict(system=system,device=device,batch=128,baseline_harness_rss_bytes=baseline_rss,
                      sampled_process_tree_peak_rss_bytes=memory.peak,
                      sampled_peak_above_harness_bytes=max(0,memory.peak-baseline_rss),
                      os_self_peak_rss_bytes=usage if sys.platform=='darwin' else usage*1024,
                      sampled_gpu_allocated_peak_bytes=memory.gpu_peak if device=='mps' else None,
                      sampled_gpu_driver_peak_bytes=memory.driver_peak if device=='mps' else None)))
if system=='lplm':model.close()
