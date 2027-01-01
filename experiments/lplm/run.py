#!/usr/bin/env python3
"""One command: generate, test, train, benchmark, plot, and write REPORT.md."""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path
import numpy as np
import psutil
import torch
from contract import *
from bridge import LPLM, compile_lana, BINARY
from baseline.transformer import Transformer, fit, sync
from baseline.frequency import Frequency
from benchmarks.measure import timed, Memory, cpu_time, device_timed
from gpu.relational import backends, graph_workload, reach, numpy_reach


def dump(name,value):
    (ROOT/'results'/name).write_text(json.dumps(value,indent=2,allow_nan=False))

def symbolic_metrics(rows,predictions):
    assert len(rows)==len(predictions), "missing predictions"
    targets=[];prob=[]
    for r,p in zip(rows,predictions):
        assert p.get('status','predicted')=='predicted',p
        a=NAMES.index(p['actor'])+1 if p['actor'] else 0
        x=OBJECTS.index(p['theme'])+1 if p['theme'] else 0
        targets.append([p['label'],a,x])
        binding=[a,x]==r['target'][1:]
        prob.append((1-EPSILON)*p['probabilities'][r['label']]*binding+EPSILON/math.prod(DOMAIN))
    return metrics(rows,targets,prob)

def metrics(rows,targets,prob):
    y=np.array([r['target'] for r in rows]);p=np.array(targets)
    return dict(accuracy=float((y==p).all(1).mean()),predicate_accuracy=float((y[:,0]==p[:,0]).mean()),
                binding_accuracy=float((y[:,1:]==p[:,1:]).all(1).mean()),
                agent_accuracy=float((y[:,1]==p[:,1]).mean()),theme_accuracy=float((y[:,2]==p[:,2]).mean()),
                nll=float(-np.log(prob).mean()),examples=len(rows))

def transformer_metrics(model,rows,device='cpu'):
    targets=[];prob=[]
    for i in range(0,len(rows),128):
        batch=rows[i:i+128];ps,ts,_=model.predict(batch,device)
        targets.extend(ts)
        for j,r in enumerate(batch):
            prob.append((1-EPSILON)*math.prod(float(ps[k][j,r['target'][k]]) for k in range(3))+EPSILON/math.prod(DOMAIN))
    return metrics(rows,targets,prob)

def symbolic_eval(model,rows,oracle=False):
    predictions=[]
    for i in range(0,len(rows),128): predictions.extend(model.predict(rows[i:i+128],oracle))
    return symbolic_metrics(rows,predictions)

def valid_length_row(length, offset=0):
    # Chain of actual transfer/sleep events, with shared agents and no padding.
    events=[];remaining=length;idx=offset
    while remaining:
        choice=next(k for k in (7,6,5,3) if k<=remaining and (remaining-k==0 or remaining-k>=3 and remaining-k!=4))
        a=NAMES[idx%len(NAMES)];b=NAMES[(idx+1)%len(NAMES)];x=OBJECTS[idx%len(OBJECTS)]
        e=dict(p=0,a=a,b=b,x=x,prop='red' if choice==7 else '')
        if choice==5: e.update(p=2,b='')
        if choice==3: e.update(p=3,b='',x='',prop='')
        events.append(e);remaining-=choice;idx+=1
    text=' '.join(map(surface,events));assert len(tokenize(text))==length
    return dict(text=text,graph=oracle(events),events=events)

def benchmark_kernels(lplm,transformer,devices,repeats):
    result=[];row=valid_length_row(32);g=row['graph']
    for kind in ['construct','traverse','match','bind','infer']:
        kw=dict(kind=kind,graph=g,text=row['text'],starts=[g['events'][0]],role=5,depth=2,repeats=20)
        measurements=[]
        for _ in range(repeats+3): measurements.append(lplm.call('kernel',**kw)['seconds']*1000/20)
        samples=measurements[3:]
        result.append(dict(system='Lana',operation=kind,device='cpu',median_ms=float(np.median(samples)),
                           p95_ms=float(np.percentile(samples,95)),std_ms=float(np.std(samples)),samples_ms=samples,
                           scope='VM operation; excludes bridge and graph JSON load except construct includes parse and construction'))
    for device in devices:
        transformer.to(device)
        with torch.inference_mode():
            x=transformer.encode([row['text']]).to(device);h=transformer.embedded(x)
            ops={'attention':lambda:transformer.attention(h,h,h,need_weights=False)[0],
                 'feedforward':lambda:transformer.ff(h),
                 'block':lambda:transformer.block(h)}
            for name,fn in ops.items():
                result.append(dict(system='Transformer',operation=name,device=device,batch=1,tokens=x.shape[1]-1,
                                   scope='resident tensors; synchronized host dispatch plus kernel',**timed(fn,device,repeats,units=1),**device_timed(fn,device,repeats)))
    transformer.to('cpu');return result

def benchmark_scaling(lplm,transformer,devices,repeats):
    result=[]
    for length in [16,32,64,128,256]:
        row=valid_length_row(length)
        result.append(dict(dimension='sentence_length',value=length,system='LPLM parsed',device='cpu',
                           **timed(lambda:lplm.predict([row]),repeats=repeats)))
        for device in devices:
            transformer.to(device)
            result.append(dict(dimension='sentence_length',value=length,system='Transformer',device=device,
                               **timed(lambda:transformer.predict([row],device),device,repeats)))
    row=valid_length_row(32)
    for batch in [1,16,128,1024]:
        rows=[row]*batch
        result.append(dict(dimension='text_batch',value=batch,system='LPLM parsed',device='cpu',
                           **timed(lambda:lplm.predict(rows),repeats=repeats,units=batch)))
        for device in devices[1:]:
            result.append(dict(dimension='text_batch',value=batch,system='LPLM hybrid',device=device,
                               **timed(lambda:lplm.hybrid_predict(rows,device),device,repeats,units=batch)))
        for device in devices:
            transformer.to(device)
            result.append(dict(dimension='text_batch',value=batch,system='Transformer',device=device,
                               **timed(lambda:transformer.predict(rows,device),device,repeats,units=batch)))
    # Independent one-factor sweeps. No Cartesian multiplication of 100K nodes
    # by 1024 batches by dense connectivity.
    for dimension,values in [('nodes',[100,1000,10000,100000]),('graph_batch',[1,16,128,1024]),
                             ('degree',[1,2,8,32,128,512]),('depth',[1,2,4,8])]:
        for value in values:
            n=value if dimension=='nodes' else 1000
            batch=value if dimension=='graph_batch' else 16
            degree=value if dimension=='degree' else 2
            depth=value if dimension=='depth' else 2
            started=time.perf_counter();edges=graph_workload(n,degree);starts=np.arange(batch,dtype=np.int64)%n
            prep=time.perf_counter()-started
            reference=numpy_reach(edges,starts,n,depth)
            for device in devices:
                et=torch.tensor(edges,device=device);st=torch.tensor(starts,device=device);sync(device)
                actual=reach(et,st,n,depth).cpu().numpy();np.testing.assert_array_equal(actual,reference)
                resident=timed(lambda:reach(et,st,n,depth),device,repeats,units=batch)
                resident.update(device_timed(lambda:reach(et,st,n,depth),device,repeats))
                def transfer_only():
                    e=torch.tensor(edges,device=device);s=torch.tensor(starts,device=device)
                    sync(device)
                    return e.cpu(),s.cpu()
                transfer=timed(transfer_only,device,repeats,units=batch)
                def hybrid():
                    e=torch.tensor(edges,device=device);s=torch.tensor(starts,device=device)
                    return reach(e,s,n,depth).cpu().numpy()
                end=timed(hybrid,device,repeats,units=batch)
                result.append(dict(dimension=dimension,value=value,system='tensor relational',device=device,
                                   nodes=n,edges=len(edges),degree=degree,depth=depth,batch=batch,
                                   graph_preparation_ms=prep*1000,input_tensor_bytes=int(edges.nbytes+starts.nbytes),
                                   frontier_bytes=batch*n*4,output_bytes=batch*n,
                                   resident=resident,transfer_round_trip=transfer,**end))
            # Lana source reference traversal: same edges, one query. Includes
            # transport and JSON ingestion, explicitly separate from tensor batch.
            if dimension=='nodes':
                g=dict(nodes=[[1,f'E{i}'] for i in range(n)],events=list(range(n)),edges=edges.tolist(),status='ok')
                result.append(dict(dimension='lana_nodes',value=n,system='Lana traversal',device='cpu',
                                   **timed(lambda:lplm.call('kernel',kind='traverse',graph=g,text='',starts=[0],role=5,depth=2,repeats=1),repeats=repeats)))
    transformer.to('cpu');return result

def evaluate_lengths(lplm,transformer):
    rng=random.Random(SEEDS['evaluation']);result=[]
    for length in [16,32,64,128,256]:
        rows=[]
        for i in range(128):
            target=event(rng);tail=surface(target)
            prefix=valid_length_row(length-len(tokenize(tail)),offset=i)
            events=prefix['events']+[target];text=prefix['text']+' '+tail
            assert len(tokenize(text))==length
            y=sample_label(target,rng)
            rows.append(dict(text=text,graph=oracle(events),target=[y,*binding(target)],label=y))
        result.append(dict(tokens=length,examples=len(rows),lplm_parsed=symbolic_eval(lplm,rows),
                           transformer=transformer_metrics(transformer,rows)))
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--repeats',type=int,default=15)
    args=parser.parse_args();assert args.epochs>0 and args.repeats>=5
    torch.set_num_threads(4);torch.manual_seed(SEEDS['training']);np.random.seed(SEEDS['evaluation']);random.seed(SEEDS['evaluation'])
    print('1. Generating data and running correctness tests.',flush=True)
    started=time.perf_counter();data=generate();data_seconds=time.perf_counter()-started
    compilation=compile_lana()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    with (ROOT/'results/tests.txt').open('w') as log:
        test=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    if not test.wasSuccessful(): raise RuntimeError((ROOT/'results/tests.txt').read_text())
    devices=backends();print(f'2. Training on CPU; available inference devices: {devices}.',flush=True)
    manifest=json.loads((ROOT/'data/manifest.json').read_text());vocab=manifest['vocabulary']
    environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
                     machine=platform.machine(),cpu_count=os.cpu_count(),ram_bytes=psutil.virtual_memory().total,
                     devices=devices,lana_binary=BINARY,lana_version=subprocess.check_output([BINARY,'version'],text=True),
                     lana_binary_sha256=hashlib.sha256(Path(BINARY).read_bytes()).hexdigest(),
                     git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
                     git_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),
                     seeds=SEEDS,torch_threads=4,compilation_seconds=compilation,data_preparation_seconds=data_seconds,
                     hardware=subprocess.check_output(['system_profiler','SPHardwareDataType','SPDisplaysDataType'],text=True) if sys.platform=='darwin' else platform.processor(),
                     gpu_name=torch.cuda.get_device_name() if 'cuda' in devices else 'Apple integrated GPU' if 'mps' in devices else None)
    environment['dataset_hashes']=manifest['hashes']
    environment['source_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*')) if p.suffix in ('.py','.lana','.sh') and '.venv' not in p.parts}
    dump('environment.json',environment)
    learning=[];models={};training={}
    for size in [100,1000,10000]:
        rows=data['train'][:size];lplm=LPLM();start=time.perf_counter();c=cpu_time()
        lplm.fit(rows)
        lm_train=dict(training_seconds=time.perf_counter()-start,seconds=time.perf_counter()-start,cpu_seconds=cpu_time()-c)
        lm_val=symbolic_eval(lplm,data['validation'])
        learning.append(dict(system='LPLM',observations=size,validation_accuracy=lm_val['accuracy'],**lm_train))
        torch.manual_seed(SEEDS['training']);transformer=Transformer(vocab)
        tr_train=fit(transformer,rows,data['validation'],epochs=args.epochs)
        tr_val=transformer_metrics(transformer,data['validation'])
        learning.append(dict(system='Transformer',observations=size,validation_accuracy=tr_val['accuracy'],**{k:v for k,v in tr_train.items() if k!='history'}))
        print(f'   {size} examples: LPLM validation {lm_val["accuracy"]:.3f}; Transformer {tr_val["accuracy"]:.3f}',flush=True)
        if size==10000:
            models=dict(lplm=lplm,transformer=transformer);training=dict(lplm=lm_train,transformer=tr_train)
        else:lplm.close()
    lplm=models['lplm'];transformer=models['transformer'];frequency=Frequency()
    start=time.perf_counter();frequency.fit(data['train']);training['frequency_seconds']=time.perf_counter()-start
    torch.manual_seed(SEEDS['training']);budget_model=Transformer(vocab)
    budget_training=fit(budget_model,data['train'],data['validation'],epochs=1000,budget_seconds=training['lplm']['training_seconds'])
    budget_result=dict(budget_seconds=training['lplm']['training_seconds'],transformer_training=budget_training,
                       transformer_validation=transformer_metrics(budget_model,data['validation']),
                       transformer_id_test=transformer_metrics(budget_model,data['id_test']),
                       transformer_compositional_test=transformer_metrics(budget_model,data['compositional_test']))
    dump('matched_budget.json',budget_result)
    dump('learning.json',learning);dump('training.json',training)
    (ROOT/'results/lplm_model.json').write_text(json.dumps(lplm.model,indent=2))
    torch.save(dict(state_dict=transformer.state_dict(),vocabulary=vocab),ROOT/'results/transformer.pt')
    evaluation={};verification={}
    for split in ['id_test','compositional_test']:
        rows=data[split]
        evaluation[split]={'lplm_parsed':symbolic_eval(lplm,rows),'lplm_oracle':symbolic_eval(lplm,rows,True),
                           'transformer':transformer_metrics(transformer,rows),'frequency':symbolic_metrics(rows,frequency.predict(rows))}
    for split in evaluation:
        for device in devices[1:]:
            rows=data[split];predictions=[]
            for i in range(0,len(rows),128):predictions.extend(lplm.hybrid_predict(rows[i:i+128],device))
            reference=[]
            for i in range(0,len(rows),128):reference.extend(lplm.predict(rows[i:i+128]))
            assert predictions==reference, 'hybrid full heldout parity failure'
            evaluation[split]['lplm_hybrid_'+device]=symbolic_metrics(rows,predictions)
            reference=[transformer.predict(rows[i:i+128])[0] for i in range(0,len(rows),128)]
            transformer.to(device);maximum=0.0
            for b,i in enumerate(range(0,len(rows),128)):
                probabilities=transformer.predict(rows[i:i+128],device)[0]
                for cpu,gpu in zip(reference[b],probabilities):
                    maximum=max(maximum,float((cpu-gpu).abs().max()))
                    torch.testing.assert_close(cpu,gpu,atol=2e-5,rtol=2e-4)
            verification[split+'_'+device+'_max_probability_difference']=maximum
            evaluation[split]['transformer_'+device]=transformer_metrics(transformer,rows,device)
            transformer.to('cpu')
    dump('evaluation.json',evaluation);dump('verification.json',verification)
    print('3. Measuring end-to-end inference and kernels.',flush=True)
    latency=[];sample=data['id_test'][:1]
    for name,fn,device in [('LPLM parsed',lambda:lplm.predict(sample),'cpu'),('LPLM oracle',lambda:lplm.predict(sample,True),'cpu'),
                           ('Lexical frequency',lambda:[render([p['label'],NAMES.index(p['actor'])+1 if p['actor'] else 0,OBJECTS.index(p['theme'])+1 if p['theme'] else 0]) for p in frequency.predict(sample)],'cpu')]:
        latency.append(dict(system=name,device=device,**timed(fn,repeats=args.repeats)))
    for device in devices:
        transformer.to(device)
        latency.append(dict(system='Transformer',device=device,**timed(lambda:transformer.predict(sample,device),device,args.repeats)))
    for device in devices[1:]:
        latency.append(dict(system='LPLM hybrid',device=device,**timed(lambda:lplm.hybrid_predict(sample,device),device,args.repeats)))
    transformer.to('cpu')
    # A genuinely fresh worker and freshly loaded model for first-prediction cost.
    cold_samples=[]
    for _ in range(5):
        start=time.perf_counter();cold=LPLM();cold.model=json.loads((ROOT/'results/lplm_model.json').read_text());cold.predict(sample)
        cold_samples.append(time.perf_counter()-start);cold.close()
    cold_seconds=float(np.median(cold_samples))
    cold_transformer={};cold_transformer_samples={}
    for device in devices:
        code='import json,time,torch; from contract import ROOT; from baseline.transformer import Transformer,sync; s=time.perf_counter(); a=torch.load(ROOT/"results/transformer.pt",weights_only=True); m=Transformer(a["vocabulary"]); m.load_state_dict(a["state_dict"]); m.to("'+device+'").eval(); m.predict([{"text":"Alice gave Bob a book."}],"'+device+'"); sync("'+device+'"); print(time.perf_counter()-s)'
        cold_transformer_samples[device]=[float(subprocess.check_output([sys.executable,'-c',code],cwd=ROOT,text=True)) for _ in range(5)]
        cold_transformer[device]=float(np.median(cold_transformer_samples[device]))
    dump('latency.json',dict(warm=latency,cold_lplm_worker_seconds=cold_seconds,cold_transformer_model_load_first_prediction_seconds=cold_transformer,
                            cold_lplm_samples_seconds=cold_samples,cold_transformer_samples_seconds=cold_transformer_samples,
                            cold_scope='excludes Python imports; LPLM worker startup+bytecode/model ingestion+first prediction; Transformer checkpoint load+device init+first prediction'))
    memory=[]
    for system in ['lplm','transformer']:
        for device in devices:
            memory.append(json.loads(subprocess.check_output([sys.executable,str(ROOT/'benchmarks/memory_probe.py'),system,device],cwd=ROOT,text=True)))
    dump('isolated_memory.json',memory)
    kernels=benchmark_kernels(lplm,transformer,devices,args.repeats);dump('kernels.json',kernels)
    print('4. Measuring independent scaling sweeps.',flush=True)
    scaling=benchmark_scaling(lplm,transformer,devices,args.repeats);dump('scaling.json',scaling)
    dump('length_accuracy.json',evaluate_lengths(lplm,transformer))
    examples=[]
    for row,pred in zip(data['compositional_test'][:12],lplm.predict(data['compositional_test'][:12])):
        examples.append(dict(input=row['text'],target=render(row['target']),prediction=pred))
    dump('examples.json',examples)
    metadata=dict(transformer_parameters=sum(p.numel() for p in transformer.parameters()),embedding=64,heads=4,feedforward=128,blocks=1,
                  lplm_count_cells=sum(len(c) for c in lplm.model['counts'].values()),lplm_contexts=len(lplm.model['counts']),
                  lplm_free_probability_parameters=len(lplm.model['counts'])*(DOMAIN[0]-1),lplm_serialized_bytes=len(json.dumps(lplm.model)),
                  output_domain=DOMAIN,probability_floor_mixture=EPSILON)
    dump('models.json',metadata);dump('fallbacks.json',lplm.fallbacks);lplm.close()
    from report import write_report
    write_report()
    print('5. Saved results/REPORT.md and figures.',flush=True)

if __name__=='__main__':main()
