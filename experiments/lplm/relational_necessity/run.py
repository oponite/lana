"""CPU experiment coordinator and fresh-process model jobs."""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from contract import ROOT, REPO, tokenize, render
from bridge import BINARY
from benchmarks.measure import timed, Memory
from relational_necessity.data import SEEDS, generate, audit, digest
from relational_necessity.models import GraphModel, Lexical, Positional, Dense, compile_model
from relational_necessity.evaluate import score

OUT = ROOT/'results/relational_necessity'
MODELS = ['lexical','positional','transformer','lplm_full','lplm_ablated']

def write_json(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n')

def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(rows)

def job(args):
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    data = json.loads((OUT/'data'/f'{args.seed}.json').read_text())
    vocab = sorted({w for r in data['train'] for w in tokenize(r['text'])})
    if args.model.startswith('lplm'): model = GraphModel(args.model=='lplm_ablated')
    elif args.model=='transformer': model = Dense(vocab,args.seed)
    else: model = Lexical() if args.model=='lexical' else Positional()
    baseline_rss = __import__('psutil').Process().memory_info().rss
    with Memory() as memory:
        start = time.perf_counter()
        if args.model=='transformer':
            training = model.fit(data['train'],data['validation'],args.epochs,args.seed)
        else:
            model.fit(data['train']); training = {}
        training_seconds = time.perf_counter()-start
    training['wall_seconds_including_validation'] = training_seconds
    training['sampled_training_process_tree_peak_rss_bytes'] = memory.peak
    folder = OUT/'runs'/f'{args.seed}_{args.model}'; folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'training.json',training)
    if args.model=='transformer':
        torch.save(dict(vocabulary=vocab,state_dict=model.model.state_dict()),folder/'model.pt')
    elif isinstance(model,GraphModel): write_json(folder/'model.json',model.model)
    else:
        # Safe local replay through training data; no pickle required.
        write_json(folder/'model.json',dict(type=args.model,training_data_sha256=digest(data['train'])))
    conditions = [(args.model,False,None)]
    if args.model=='lplm_full':
        conditions += [('lplm_oracle',True,None),('lplm_perturbed',False,True)]
    if args.model=='lplm_ablated': conditions += [('lplm_ablated_oracle',True,None)]
    metrics=[]; examples=[]; timings=[]; query_rows=[]
    for name,oracle,perturb in conditions:
        def predict(rows):
            if isinstance(model,GraphModel): return model.predict(rows,oracle,perturb)
            return model.predict(rows)
        for split in ['validation','role','compositional','surface_probe','depth_1','depth_2','depth_4','depth_8']:
            rows=data[split]; predictions,laws=predict(rows)
            metrics.append(dict(seed=args.seed,model=name,split=split,**score(rows,predictions,laws)))
            if split in ['role','compositional','depth_1','depth_8','surface_probe']:
                selected = [0,1]
                if split=='role':
                    pair=rows[0]['pair']; selected=[i for i,r in enumerate(rows) if r['pair']==pair]
                for i in selected:
                    ex = dict(seed=args.seed,model=name,split=split,text=rows[i]['text'],
                              expected=rows[i]['target'],prediction=predictions[i],
                              expected_sentence=render(rows[i]['target']),
                              sentence=render(predictions[i]) if min(predictions[i])>=0 else None)
                    if isinstance(model,GraphModel):
                        ex['trace'] = model.raw([rows[i]],oracle,perturb)[0]
                        ex['input_graph'] = rows[i]['graph']
                    examples.append(ex)
        # The measured wrapper includes raw text ingestion and sentence realization.
        def end_to_end(rows):
            predictions,_ = predict(rows)
            return [render(p) if min(p)>=0 else 'unsupported' for p in predictions]
        latency = timed(lambda:end_to_end(data['role'][:1]), repeats=args.repeats)
        timings.append(dict(seed=args.seed,model=name,scope='continuation_batch_1',depth=0,
                            training_seconds=training_seconds,baseline_harness_rss_bytes=baseline_rss,**latency))
        for depth in [1,2,4,8]:
            rows=data[f'depth_{depth}']
            timing=timed(lambda:end_to_end(rows[:1]),repeats=args.repeats)
            metric=next(m for m in metrics if m['model']==name and m['split']==f'depth_{depth}')
            timings.append(dict(seed=args.seed,model=name,scope='continuation_depth',depth=depth,
                                exact_accuracy=metric['exact_accuracy'],**timing))
        if isinstance(model,GraphModel):
            for depth in [1,2,4,8]:
                rows=data[f'depth_{depth}']; ablate=model.ablated if perturb is None else perturb
                qs=model.queries(rows,oracle,ablate)
                timing=timed(lambda:model.queries(rows[:1],oracle,ablate),repeats=args.repeats)
                query_rows.append(dict(seed=args.seed,model=name,depth=depth,n=len(rows),
                                  query_accuracy=sum(q['answer']==r['answer'] and q['status']=='answered'
                                                     for q,r in zip(qs,rows))/len(rows),**timing))
                if depth in [1,8]: examples.append(dict(seed=args.seed,model=name,split='typed_query',
                                                       depth=depth,text=rows[0]['text'],query={k:rows[0][k] for k in ['start','theme','depth']},
                                                       expected=rows[0]['answer'],trace=qs[0]))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(folder/'measurements.json',dict(metrics=metrics,timings=timings,queries=query_rows,
        examples=examples,os_self_peak_rss_bytes=peak if sys.platform=='darwin' else peak*1024))
    if isinstance(model,GraphModel): model.close()
    print(f'{args.seed} {args.model}: fit {training_seconds:.3f}s',flush=True)

def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    for folder in ['data','runs','charts']: (OUT/folder).mkdir(exist_ok=True)
    compile_model()
    manifests={}
    for seed in SEEDS:
        data=generate(seed); manifests[seed]=audit(data)
        write_json(OUT/'data'/f'{seed}.json',data)
    write_json(OUT/'manifest.json',dict(seeds=SEEDS,partitions=manifests,epochs=args.epochs,
                                     repeats=args.repeats,threads=4))
    environment=dict(platform=platform.platform(),python=sys.version,torch=torch.__version__,
        numpy=np.__version__,binary=BINARY,binary_sha256=hashlib.sha256(Path(BINARY).read_bytes()).hexdigest(),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),
        cpu=platform.processor(),cpu_count=os.cpu_count(),
        ram_bytes=__import__('psutil').virtual_memory().total,
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in list((ROOT/'relational_necessity').glob('*.py'))+
                          list((ROOT/'relational_necessity').glob('*.lana'))+
                          list((ROOT/'lana').glob('*.lana'))+
                          [ROOT/'baseline/transformer.py',ROOT/'benchmarks/measure.py',ROOT/'contract.py']})
    write_json(OUT/'environment.json',environment)
    for seed in SEEDS:
        for model in MODELS:
            subprocess.run([sys.executable,'-m','relational_necessity.run','--job','--seed',str(seed),
                            '--model',model,'--epochs',str(args.epochs),'--repeats',str(args.repeats)],
                           cwd=ROOT,check=True)
    metrics=[]; timings=[]; queries=[]; examples=[]; memory=[]
    for seed in SEEDS:
        for model in MODELS:
            folder=OUT/'runs'/f'{seed}_{model}'
            result=json.loads((folder/'measurements.json').read_text())
            metrics+=result['metrics']; timings+=result['timings']; queries+=result['queries'];examples+=result['examples']
            training=json.loads((folder/'training.json').read_text())
            memory.append(dict(seed=seed,model=model,os_self_peak_rss_bytes=result['os_self_peak_rss_bytes'],
                               **{k:v for k,v in training.items() if k.startswith('sampled_')}))
    write_csv(OUT/'metrics.csv',metrics)
    write_csv(OUT/'ablation_results.csv',[r for r in metrics if r['model'].startswith('lplm')])
    write_csv(OUT/'scaling_results.csv',timings+[{**q,'scope':'typed_query'} for q in queries])
    write_json(OUT/'paired_examples.json',examples)
    write_json(OUT/'timings.json',timings)
    write_csv(OUT/'memory.csv',memory)
    from relational_necessity.report import report
    report(OUT,metrics,timings,queries)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--repeats',type=int,default=15)
    parser.add_argument('--job',action='store_true')
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--model',choices=MODELS)
    args=parser.parse_args()
    if args.epochs<1 or args.repeats<5: parser.error('epochs >= 1 and repeats >= 5 required')
    job(args) if args.job else main(args)
