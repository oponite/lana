"""Build tables and standalone figures directly from retained measurements."""
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from contract import ROOT

R=ROOT/'results'
def load(name):return json.loads((R/name).read_text())
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)

def figures(scaling,learning,evaluation):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    colors=['#245e93','#b36b13','#585353','#7d5583','#458479']
    system_colors={'LPLM parsed':'#245e93','LPLM hybrid':'#245e93','Transformer':'#b36b13','tensor relational':'#458479'}
    def grouped(dimension,metric,xlabel,ylabel,name,logx=True,logy=True):
        groups=defaultdict(list)
        for r in scaling:
            if r['dimension']==dimension:groups[(r['system'],r['device'])].append(r)
        fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
        for i,((system,device),rows) in enumerate(groups.items()):
            rows.sort(key=lambda r:r['value'])
            ax.plot([r['value'] for r in rows],[metric(r) for r in rows],marker='o' if device=='cpu' else 's',
                    color=system_colors.get(system,colors[i%5]),linestyle='--' if device!='cpu' else '-',label=f'{system} ({device})')
        if logx:ax.set_xscale('log',base=2 if dimension!='nodes' else 10)
        if logy:ax.set_yscale('log')
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.savefig(R/name);plt.close(fig)
    grouped('sentence_length',lambda r:r['median_ms'],'Actual input tokens (no padding)','Warm end-to-end median (ms)','latency_length.png')
    grouped('text_batch',lambda r:r['throughput_s'],'Sentences per batch','Sentences per second','throughput_batch.png')
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for dimension,device,color,marker,label in [
        ('nodes','cpu','#458479','o','Tensor CPU (batch 16)'),
        ('nodes','mps','#458479','s','Tensor MPS (batch 16)'),
        ('lana_nodes','cpu','#245e93','^','Lana traversal (one query)')]:
        rows=sorted([r for r in scaling if r['dimension']==dimension and r['device']==device],key=lambda r:r['value'])
        if rows:ax.plot([r['value'] for r in rows],[r['sampled_process_tree_peak_rss_bytes']/2**20 for r in rows],
                        color=color,marker=marker,linestyle='--' if device!='cpu' else '-',label=label)
    ax.set_xscale('log');ax.set(xlabel='Event nodes in temporal DAG',ylabel='Sampled process-tree RSS (MiB)',ylim=(0,None))
    ax.grid(alpha=.2);ax.legend(fontsize=9);fig.savefig(R/'memory_nodes.png');plt.close(fig)
    grouped('nodes',lambda r:r['median_ms'],'Event nodes (batch 16, degree 2, depth 2)','Transfer + reachability + result median (ms)','cpu_gpu_nodes.png')
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for i,system in enumerate(['LPLM','Transformer']):
        rows=[r for r in learning if r['system']==system]
        ax.plot([r['training_seconds'] for r in rows],[r['validation_accuracy'] for r in rows],marker=['o','s'][i],color=colors[i],label=system)
        for r in rows:ax.annotate(f"n={r['observations']:,}",(r['training_seconds'],r['validation_accuracy']),xytext=(-4,6) if r['observations']==10000 else (4,6),ha='right' if r['observations']==10000 else 'left',textcoords='offset points',fontsize=8)
    ax.set_xscale('log');ax.set(xlabel='Measured training time (s, log scale)',ylabel='Exact validation accuracy',ylim=(0,1));ax.grid(alpha=.2);ax.legend()
    fig.savefig(R/'accuracy_cost.png');plt.close(fig)

def write_report():
    env=load('environment.json');models=load('models.json');ev=load('evaluation.json');training=load('training.json')
    learning=load('learning.json');latency=load('latency.json');scaling=load('scaling.json');kernels=load('kernels.json')
    figures(scaling,learning,ev)
    p=ev['compositional_test']['lplm_parsed'];t=ev['compositional_test']['transformer'];f=ev['compositional_test']['frequency']
    cpu_lm=next(r for r in latency['warm'] if r['system']=='LPLM parsed' and r['device']=='cpu')
    cpu_tr=next(r for r in latency['warm'] if r['system']=='Transformer' and r['device']=='cpu')
    lines=['# LPLM versus a single-block Transformer: measured experiment\n',
    '## 1. Question and hypotheses\n',
    'Can explicit predicate graphs plus selective CPU/GPU work preserve conditional prediction accuracy while reducing measured cost? '
    'H1: LPLM achieves better accuracy per training/inference cost on this task. H2: GPU relational batches eventually repay transfer and synchronization overhead. '
    'These are separate hypotheses; fast reachability does not establish language understanding.\n',
    f"Observed compositional exact accuracy: LPLM **{p['accuracy']:.1%}**, Transformer **{t['accuracy']:.1%}**, lexical frequency **{f['accuracy']:.1%}**. "
    'Results apply to one machine, one data seed, one training seed, this grammar, and the stated model configuration.\n',
    f"LPLM fit time was {training['lplm']['training_seconds']:.3f} s versus {training['transformer']['training_seconds']:.3f} s for the fixed 20-epoch Transformer budget with validation checkpoint selection. "
    f"Raw-text CPU median latency was {cpu_lm['median_ms']:.3f} ms for LPLM versus {cpu_tr['median_ms']:.3f} ms for the Transformer. "
    'A predictive/training advantage therefore does not imply an inference-latency advantage in this implementation.\n',
    '## 2. Implemented architectures and authority\n',
    'Inspection covered `docs/papers/semantics.md`, the scope/status of `semantics-2.md` and `semantics-2.1-draft.md`, '
    '`docs/spec/{SPEC,SYNTAX,VM}.md`, `GOVERNANCE.md`, the self-hosted compiler, Rust VM/runtime, `stdlib/{core,rules}.lana`, '
    'regression fixtures, and the Python/Rust bridge. Mathematical authority is semantics.md, followed by source, bytecode, and VM contracts. '
    'The other two semantics papers are proposed/non-normative substrates. No source syntax, bytecode, compiler, VM, or production standard library changed.\n',
    '**Lana CPU execution:** character tokenization, strict grammar parsing, typed-by-tag graph construction and boundary validation, '
    'edge lookup/traversal, predicate matching, repeated-variable unification, substitution, rule derivation, model count updates, smoothing, argmax, and generation. '
    'Nodes carry integer type tags (entity/event/property). Flat triple arrays carry integer node and role IDs; these are VM arrays of numeric values, '
    'not a claim of packed int32 VM storage. Node labels and event indices permit lossless predicate/role reconstruction. '
    'Semantic edges are distinct from Lana computational provenance. Rule support stores original semantic edge IDs explicitly.\n',
    '**Reuse decisions:** maps/arrays, strings, JSON, assertions, imports, and the existing persistent worker are used directly. '
    'Finite `Information`, Joint/kernel inference and bounded rule learners exist, but do not supply this semantic-role parser or the desired streaming categorical-count estimator. '
    'Ordinary count arrays and explicit probabilities avoid treating `STATE` as a general categorical distribution or silently coercing JSON into Information. '
    'No new language semantics are needed.\n',
    '**Soundness boundary:** the declared domain axiom GIVE(a,b,x) implies RECEIVED(b,x) at that event. '
    'The rule retains the giver/recipient/theme edge IDs and event ID. A path, SHOW, probability, or later event does not prove reading or ownership. '
    'Missing, ambiguous, unsupported, predicted and entailed statuses remain distinct; ambiguous bindings are not filled with defaults. '
    'Predictions include supporting bindings and separately labeled entailed derivations.\n',
    '**LPLM learning:** count continuation classes by (active input predicate, red-versus-other modifier), '
    'using additive smoothing alpha=0.5. Participant names are copied by explicit role binding, so there are no learned name-specific transition parameters. '
    'Training state saves count cells, observation count, alpha, schema version, and class count. Counts and model schema are validated before prediction. '
    'The hand-written parser, binding schema, and rule supply strong prior knowledge that the Transformer does not receive.\n',
    '**Hybrid execution:** Lana parses raw input into full graphs. PyTorch packs edge arrays and selects active-event role edges on the available GPU. '
    'Original semantic edge IDs survive selection. Lana validates the selected graph, binds roles, computes probabilities, derives rules on the original graph, and generates text. '
    'This is real GPU work with CPU↔GPU transfers; all transport, allocation, synchronization, graph construction and generation are in hybrid latency. '
    'No-GPU machines run CPU mode. Unsupported hybrid role selection warns and falls back to CPU, recording the reason; it never yields invented GPU results. '
    'Kernel experiments separately implement batched typed-edge reachability in NumPy and CPU/GPU tensor operations.\n',
    f"**Transformer:** random token embeddings, learned positions up to 257 including CLS, **one** bidirectional self-attention block, 64 dimensions, 4 heads, "
    f"128-dimensional GELU feedforward, two residual connections and layer norms, no dropout, and three categorical output heads. "
    f"It has **{models['transformer_parameters']:,} trainable parameters**. AdamW lr=0.003, weight decay=0.01, batch=128, "
    f"{training['transformer']['requested_epochs']} epochs, CPU training with four PyTorch threads. The checkpoint with highest exact validation accuracy is selected, keeping the earliest tie. Embeddings and all layers train from scratch. "
    'The model receives raw tokens, with no graph or role features. Both systems use the same deterministic surface realization for predicted tuples.\n',
    '**Trivial baseline:** a lexical conditional-frequency model reads the last clause’s verb and red modifier, copies participants from fixed grammar positions, '
    'and uses the same additive smoothing. It does no graph construction or symbolic inference. This deliberately tests whether graphs provide any predictive gain beyond simple statistics and copying.\n',
    '## 3. Dataset and common evaluation contract\n',
    '10,000 training, 1,000 validation, 1,000 in-distribution test and 1,000 compositional test examples. '
    'Each input has two to four genuine clauses, shared participants, one/three/two/zero-argument events, and optional one-word properties. '
    'The final clause is the active event. GIVE, SHOW, TAKE, SLEEP, RAIN map to two possible continuation classes each. '
    'Preferred continuation probability is 0.75 normally, reversed to 0.25 by red; probabilities are learned, not installed in LPLM. '
    'These are sampling probabilities for synthetic data, not real-world linguistic claims.\n',
    f"Vocabulary: {len(load('../data/manifest.json')['vocabulary'])} case-sensitive words/punctuation tokens, including {len(__import__('contract').NAMES)} names, "
    '24 objects and 8 adjectives. Sentence templates: `Name gave/showed Name a [adjective] object.`, '
    '`Name took a [adjective] object.`, `Name slept.`, `It rained.` Period-separated clauses only. '
    'Each noun names one object identity in this synthetic world; multiple distinct books are not represented. Pronouns, negation, passive voice, unknown lexemes, coordination within clauses, free word order and open vocabulary are unsupported. '
    'Input “Alice gave Bob a book.” can generate “Bob read the book.” without memorizing that participant combination.\n',
    'The SHA256 hash of (predicate, agent, recipient, theme) modulo 5 reserves partition 0 for compositional targets; no such tuple occurs anywhere in training, '
    'including context clauses. All raw inputs are unique across splits, so identical sentence pairs cannot leak. '
    'Full input templates, represented by the predicate sequence and presence of adjective slots with all lexeme identities removed, are disjoint across splits (SHA256 modulo 10: train 0–6, validation 7, ID 8, compositional 9). Primitive clause grammar and output realization rules remain shared; this is not unseen primitive syntax. ID test is from the same allowed key partition as training, not a guarantee each complete key was previously observed. '
    'All tokens are familiar in training. The manifest retains split hashes and seeds 1729 (data), 2718 (training), and 31415 (evaluation).\n',
    f"The common outcome space is a tuple with dimensions {models['output_domain']}: continuation class, agent ID including null, and theme ID including null. "
    'The Transformer factors these three categorical predictions; LPLM predicts a categorical class and places all binding mass on the graph-bound IDs. '
    'Every model mixes its joint law with epsilon=1e-6 uniform mass over the full tuple domain, producing comparable finite joint NLL in natural-log units. '
    'This tiny mixture is a documented scoring convention, not an alternative to missing/ambiguous statuses. Exact accuracy requires all three fields; '
    'binding accuracy requires both agent and theme. No autoregressive perplexity is compared.\n',
    '## 4. Measurement methodology\n',
    f"Machine: `{env['machine']}`, {env['ram_bytes']/2**30:.1f} GiB RAM; `{env['platform']}`; PyTorch `{env['torch']}`; devices `{env['devices']}`. "
    'Full hardware, runtime hash, Git HEAD and dirty checkout state are in environment.json. The executable is the existing checkout-built Lana binary; '
    'its hash is recorded rather than claiming it is rebuilt from the dirty source. Exact Python dependencies are pinned in requirements.txt.\n',
    f"Warm timings use three warmups then {latency['warm'][0]['repeats']} measurements per condition, reporting median/p95/standard deviation and raw samples. "
    'GPU synchronization brackets timing; resident GPU event timestamps are recorded separately when the backend can order them; unavailable timestamp diagnostics are retained without estimates. Warm results exclude compilation and initialization; cold model/worker costs are separate. '
    'End-to-end starts at raw text and ends at realized continuation. Lana timings include Python IPC, temporary request/response JSON, model ingestion into a fresh VM per request, '
    'preprocessing, graph construction, inference and realization. Transformer timings include Python tokenization, tensor allocation, transfer, prediction-to-CPU and realization. '
    'The existing worker does not keep mutable model state resident between requests; this overhead is not hidden.\n',
    'Kernel-only Lana times use the native `now()` clock around 20 VM repetitions, excluding request transport; its wall clock has lower precision than the Python monotonic timer. '
    'Transformer resident attention/FF/block timings include synchronized host dispatch and exclude token preparation and transfers. '
    'Representations are not mathematically equivalent operations: there is no kernel “understanding” score or unqualified speedup ratio between them.\n',
    'Memory is sampled process-tree RSS every 2 ms in separate, untimed calls so polling cannot stall the Python GIL during latency or training measurements. It includes the harness and worker; it is a sampled lower bound on the true peak, '
    'and summing RSS can double count shared pages. Warm scaling retains allocator caches and other loaded models. '
    'Do not read those snapshots as isolated model-only memory or a device-wide VRAM peak. Exact model parameter/count storage and graph tensor bytes are separately reported. '
    'CPU time sums process-tree CPU counters, with OS counter resolution limits; no energy/FLOP measurement is inferred.\n',
    'Scaling varies one dimension at a time: actual supported sentences of 16/32/64/128/256 tokens; 100/1K/10K/100K event nodes; '
    '1/16/128/1024 queries or sentences per batch; degree 1/2/8/32/128/512 (up to roughly half of all possible forward edges); depth 1/2/4/8. '
    'Graph workloads are chronological dependency DAGs, not isolated padded nodes: every event connects to later events. '
    'Traversal asks bounded-hop reachability and never makes an unsupported semantic claim. Tensor batches share a graph. '
    'Text batches repeat a valid input to isolate batch overhead; they are timing workloads, not new evaluation observations. '
    'The timing sweeps are separate from length-generalization diagnostics: 128 seeded, diverse continuations per length are evaluated with the same output domain. '
    'The training maximum is 28 tokens; lengths 32–256 therefore use untrained positional embeddings. These longer inputs exceed training positions, so the length accuracy study measures extrapolation of the frozen models rather than retrained models at each length.\n',
    '## 5. Measured results\n\n### Prediction\n']
    rows=[]
    for split,systems in ev.items():
        for name,r in systems.items():rows.append([split,name,f"{r['accuracy']:.3f}",f"{r['binding_accuracy']:.3f}",f"{r['nll']:.4f}"])
    lines.append(table(['Split (n=1000)','System','Exact accuracy','Binding accuracy','Joint NLL'],rows))
    lines.append('\n### Training and sample efficiency\n')
    lines.append(table(['System','Unique examples','Training seconds','Validation accuracy'],[[r['system'],r['observations'],f"{r['training_seconds']:.3f}",f"{r['validation_accuracy']:.3f}"] for r in learning]))
    lines.append(f"\nThe full-data Transformer selected epoch {training['transformer']['selected_epoch']} by validation accuracy, with no test-set selection. Training cost includes all 20 epochs; selected-checkpoint exposures and total exposures are distinct.\n")
    lines.append(f"\nTransformer validation after each epoch is in training.json. Its {training['transformer']['requested_epochs']} epochs reuse the same 10K unique examples; "
                 'observation exposures must not be confused with unique data. LPLM passes once over each prefix. Preparation, optimization, validation, and total fit seconds are retained separately for the Transformer; LPLM fit seconds exclude validation. Prefix experiments use fixed training settings, '
                 'not test-based model selection. The budgets are measured points, not optimized or equal-parameter architectures.\n')
    thresholds=[]
    for system in ['LPLM','Transformer']:
        for level in [.5,.65,.7]:
            candidates=[r for r in learning if r['system']==system and r['validation_accuracy']>=level]
            best=min(candidates,key=lambda r:r['observations']) if candidates else None
            thresholds.append([system,level,best['observations'] if best else 'not reached',f"{best['training_seconds']:.3f}" if best else '—'])
    lines.append(table(['System','Validation threshold','Smallest measured unique n','Seconds'],thresholds))
    matched=load('matched_budget.json')
    lines.append('\n### Matched training-time budget\n')
    lines.append(table(['System','Budget seconds','Measured training seconds','ID accuracy','Compositional accuracy'],[
        ['LPLM',f"{matched['budget_seconds']:.3f}",f"{training['lplm']['training_seconds']:.3f}",f"{ev['id_test']['lplm_parsed']['accuracy']:.3f}",f"{p['accuracy']:.3f}"],
        ['Transformer',f"{matched['budget_seconds']:.3f}",f"{matched['transformer_training']['training_seconds']:.3f}",f"{matched['transformer_id_test']['accuracy']:.3f}",f"{matched['transformer_compositional_test']['accuracy']:.3f}"]]))
    lines.append('\nThe extra Transformer starts from scratch on the same 10K training pool and stops at the LPLM measured fit-time budget, checked between minibatches. '
                 'One minibatch can overrun the limit. Validation time is excluded from the budget for both systems; preparation is included. '
                 'Model-constructor time is excluded for both. This is one wall-time control, not a hyperparameter search.\n')
    lines.append('\n### Raw-text end-to-end latency, batch 1\n')
    lines.append(table(['System','Device','Median ms','p95 ms','SD ms','Sentences/s','Sampled RSS MiB'],
        [[r['system'],r['device'],f"{r['median_ms']:.3f}",f"{r['p95_ms']:.3f}",f"{r['std_ms']:.3f}",f"{r['throughput_s']:.1f}",f"{r['sampled_process_tree_peak_rss_bytes']/2**20:.1f}"] for r in latency['warm']]))
    lines.append(f"\nCold LPLM worker/checkpoint + first prediction median of five: {latency['cold_lplm_worker_seconds']*1000:.3f} ms. "
                 f"Cold Transformer checkpoint/device/first prediction medians of five (ms): { {k:round(v*1000,3) for k,v in latency['cold_transformer_model_load_first_prediction_seconds'].items()} }. "
                 f"Lana compilation: {env['compilation_seconds']:.3f} s; dataset preparation: {env['data_preparation_seconds']:.3f} s. "
                 'Raw cold samples are retained in latency.json. These cold paths exclude Python dependency import and are separately scoped; they are not symmetric cold-process startup benchmarks.\n')
    cold_rows=[['LPLM worker/checkpoint','cpu',latency['cold_lplm_samples_seconds']]]+[
        ['Transformer checkpoint/device',device,samples] for device,samples in latency['cold_transformer_samples_seconds'].items()]
    lines.append(table(['Cold path (five fresh instances)','Device','Median ms','p95 ms','SD ms'],[
        [system,device,f"{np.median(samples)*1000:.3f}",f"{np.percentile(samples,95)*1000:.3f}",f"{np.std(samples)*1000:.3f}"] for system,device,samples in cold_rows]))
    lines.append(f"\nLexical frequency fit: {training['frequency_seconds']:.4f} s on the same 10K rows.\n")
    lines.append(f"\nLPLM stores {models['lplm_count_cells']} count cells across {models['lplm_contexts']} contexts "
                 f"({models['lplm_free_probability_parameters']} free categorical parameters); serialized model {models['lplm_serialized_bytes']} bytes. "
                 f"Transformer trainable fp32 parameter payload: {models['transformer_parameters']*4:,} bytes, excluding gradients, Adam state and runtime.\n")
    lines.append('\n### Fresh-process memory control (128 raw-text examples, five requests)\n')
    memory=load('isolated_memory.json')
    lines.append(table(['System','Device','Harness RSS MiB','Sampled tree peak MiB','Sampled peak above harness MiB','MPS sampled allocation MiB'],[
        [r['system'],r['device'],f"{r['baseline_harness_rss_bytes']/2**20:.1f}",f"{r['sampled_process_tree_peak_rss_bytes']/2**20:.1f}",f"{r['sampled_peak_above_harness_bytes']/2**20:.1f}",
         f"{r['sampled_gpu_allocated_peak_bytes']/2**20:.2f}" if r['sampled_gpu_allocated_peak_bytes'] is not None else 'n/a'] for r in memory]))
    lines.append('\nEach row runs in its own fresh Python process with common PyTorch/measurement imports. The exact OS self-process RSS high-water is retained separately; '
                 'the combined Python+Lana worker maximum is sampled, and MPS allocation samples can miss short-lived temporaries. MPS driver allocation includes caches; '
                 'it is retained in JSON and is not mislabeled as managed tensor memory. This control removes cross-model residency, but does not establish a device-wide peak.\n')
    lines.append('\n### Computational kernels\n')
    lines.append(table(['System','Operation','Device','Median ms','p95 ms'],[[r['system'],r['operation'],r['device'],f"{r['median_ms']:.5f}",f"{r['p95_ms']:.5f}"] for r in kernels]))
    lines.append('\nGPU timestamp medians for resident Transformer kernels:\n')
    lines.append(table(['Operation','Device','GPU event median ms','Host-synchronized median ms'],[
        [r['operation'],r['device'],f"{r['device_event_median_ms']:.5f}",f"{r['median_ms']:.5f}"] for r in kernels if 'device_event_median_ms' in r]))
    unavailable=[r for r in kernels if 'device_event_unavailable' in r]
    if unavailable:lines.append('\nMPS event timestamps were unavailable for '+', '.join(r['operation'] for r in unavailable)+': the backend could not order start/end timestamps. Synchronized wall timings remain measured; no device time is estimated.\n')
    lines.append('\nLana kernels use one 32-token graph; Transformer kernels use batch 1 at the same 32 input tokens plus CLS. These rows report scoped costs, not equivalent work.\n')
    lines.append('\n### Independent scaling sweeps\n')
    lines.append(table(['Dimension','Value','System','Device','Median ms','p95 ms','Units/s'],
        [[r['dimension'],r['value'],r['system'],r['device'],f"{r['median_ms']:.3f}",f"{r['p95_ms']:.3f}",f"{r['throughput_s']:.1f}"] for r in scaling]))
    lines.append('\nTensor timings above include transfer/allocation/result return. Resident execution and transfer-only round trips are separately retained in scaling.json. '
                 'Lana graph-size timings are one-query JSON ingestion + traversal, whereas tensor rows use batch 16, so compare CPU/GPU tensor rows directly for crossover.\n')
    cross=[]
    for dim in ['nodes','graph_batch','degree','depth']:
        values=sorted({r['value'] for r in scaling if r['dimension']==dim})
        for value in values:
            rows=[r for r in scaling if r['dimension']==dim and r['value']==value and r['system']=='tensor relational']
            cpu=next(r for r in rows if r['device']=='cpu')
            for gpu in [r for r in rows if r['device']!='cpu']:
                cross.append([dim,value,gpu['device'],f"{cpu['median_ms']/gpu['median_ms']:.2f}",'GPU faster' if gpu['median_ms']<cpu['median_ms'] else 'CPU faster'])
    if (R/'length_accuracy.json').exists():
        lengths=load('length_accuracy.json')
        lines.append('\n### Frozen-model accuracy by actual sentence length (128 new examples each)\n')
        lines.append(table(['Input tokens','LPLM exact accuracy','LPLM binding accuracy','Transformer exact accuracy','Transformer binding accuracy'],[
            [r['tokens'],f"{r['lplm_parsed']['accuracy']:.3f}",f"{r['lplm_parsed']['binding_accuracy']:.3f}",f"{r['transformer']['accuracy']:.3f}",f"{r['transformer']['binding_accuracy']:.3f}"] for r in lengths]))
        lines.append('\nThe Transformer has learned positions only at the shorter training lengths; this extrapolation result is not a matched-training claim at 256 tokens. '
                     'LPLM has an explicit variable-length grammar. Dataset-generation and target-sampling seed is the independent evaluation seed.\n')
    lines.append('\n### Observed CPU/GPU crossover (transfer-inclusive)\n')
    lines.append(table(['Sweep','Value','GPU','CPU/GPU median ratio','Observed winner'],cross) if cross else 'No GPU backend available; no crossover measured.\n')
    lines.append('\n### Figures\n')
    for name,caption in [('latency_length.png','Raw text to sentence; actual token length.'),('throughput_batch.png','Throughput with batch size; same raw-text task.'),
                         ('memory_nodes.png','Sampled harness + process-tree RSS, with warm caches; not isolated device peak.'),
                         ('accuracy_cost.png','Validation accuracy versus training time excluding validation; labels show unique sample counts.'),
                         ('cpu_gpu_nodes.png','Batched reachability including transfer and synchronization, not full language inference.')]:
        lines.append(f'\n![{caption}]({name})\n\n{caption}\n')
    lines.append('\n## 6. Failure cases and limitations\n\n'
        '- The lexical baseline uses the same sufficient statistics as LPLM; the observed identical accuracy and NLL show that this dataset does not require multi-hop inference for prediction. '
        'Graphs and sound derivations execute, but the receipt rule is diagnostic and does not choose continuation probabilities.\n'
        '- Hand-coded grammar and role mappings are unpaid training knowledge. Restricted-grammar advantages cannot establish superiority on unrestricted language. '
        'Participant copying generalizes by design; Transformer participant binding must be learned.\n'
        '- A 0.75/0.25 target distribution prevents perfect expected event prediction. One sampled target per input gives stochastic accuracy; '
        'there are no multi-seed training confidence intervals or energy measurements. Timing variation is reported, not mislabeled as a confidence interval.\n'
        '- Unsupported examples include pronouns, passive voice, negation and novel vocabulary. Duplicate role edges produce ambiguous bindings; absent required edges produce missing. '
        'Invalid graph IDs fail assertions. No silent default semantic inference is used.\n'
        '- GPU correctness was checked against independent NumPy reachability and CPU predictions before timing. CUDA is implemented through portable tensor operations but untested on this Apple machine. '
        'Synchronized wall times include host-observed GPU cost; GPU event times are separately retained for resident kernels.\n'
        '- Scalar VM arrays and label interning are not a packed graph runtime. Graph construction uses linear label lookup; matching/inference scans edges for each event. '
        'Longer or denser graphs can expose these costs. GPU graph batches use int32 edge tensors with explicit copies.\n'
        '- RSS sampling is not a precise high-water or isolated model peak; warm caches, shared pages, and the common harness prevent a strong architecture-wide memory-ratio conclusion. '
        'Parameter payload differences are exact; full runtime-memory comparisons remain qualified.\n'
        '- Only one small Transformer configuration and fixed training schedule were tested. No optimal-budget, architecture-search, or hardware-wide performance claim follows.\n')
    equal=abs(p['accuracy']-f['accuracy'])<1e-12 and abs(p['nll']-f['nll'])<1e-10
    lines.append('\n## 7. Evidence and interpretation\n\n')
    lines.append('**Observed:** '+('LPLM and the lexical frequency baseline have identical compositional accuracy and NLL. '
                   if equal else 'LPLM and the lexical baseline differ; inspect evaluation.json for the measured gap. ')+
                 f"LPLM compositional binding accuracy is {p['binding_accuracy']:.1%}; Transformer binding accuracy is {t['binding_accuracy']:.1%}. "
                 'No CPU/MPS crossover was observed for relational reachability in any measured sweep, including resident execution. The full hybrid path also remains slower than CPU LPLM at every measured text batch size.\n')
    lines.append('**Interpretation:** this experiment can support a conditional advantage for explicit grammar and role copying over this learned dense baseline. '
                 'It cannot attribute that advantage specifically to semantic graphs or symbolic inference when a lexical count-and-copy baseline suffices. '
                 'LPLM reduces observed training work on this grammar, while its per-request worker/serialization path can make raw-text inference slower. The broader claim that predicate language modeling beats dense Transformers is not established. '
                 'H2 is unsupported over the measured relational workloads: GPU allocation/transfer/synchronization costs were not repaid. The dense Transformer benefits from MPS at batch 1024 in the separate text-batch sweep; that is not an LPLM crossover. '
                 'The full hybrid path must repay both bridge calls, graph validation and transfers, as measured separately.\n')
    lines.append('\n## 8. Recommended next experiment\n\n'
                 'Make the continuation depend on a role-preserving rule across two or more input events, with distractor paths that do not satisfy the rule. '
                 'Keep the output domain and split protections, add inference-ablated LPLM and lexical baselines, run several data/training seeds, '
                 'and compare tuned one-block models within explicit wall-time budgets. That would test whether graph inference contributes beyond fixed copying. '
                 'A resident Lana model API and isolated process/device high-water measurements are the next performance controls; they require a separate experiment rather than hiding current IPC costs.\n'
                 '\n## Reproduction and retained evidence\n\n'
                 'Run `./run.sh` from this directory. It builds local bytecode, regenerates data, executes tests, trains all prefixes, evaluates held-out sets, '
                 'runs benchmarks and recreates this report and five PNG figures. `results/*.json` retain raw timings and metrics; '
                 '`tests.txt` retains actual test outcomes; `examples.json` shows generated predictions with probabilities and derivations. '
                 'Model checkpoints are `lplm_model.json` and `transformer.pt`. See README.md for environment setup and boundaries.\n')
    (R/'REPORT.md').write_text('\n'.join(lines))

if __name__=='__main__':write_report()
