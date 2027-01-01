"""Create the report and five requested figures from retained measurements only."""
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from relational_necessity.data import SEEDS
from relational_necessity.evaluate import paired_interval

MAIN=['lexical','positional','transformer','lplm_full','lplm_ablated']
LABELS={'lexical':'Lexical','positional':'Positional','transformer':'Transformer',
        'lplm_full':'LPLM full','lplm_ablated':'LPLM ablated','lplm_oracle':'LPLM oracle',
        'lplm_perturbed':'LPLM perturbed','lplm_ablated_oracle':'Ablated oracle'}

def report(out, metrics, timings, queries):
    def values(model, split, field='exact_accuracy'):
        return [next(r[field] for r in metrics if r['seed']==seed and r['model']==model and r['split']==split) for seed in SEEDS]
    def mean(model,split,field='exact_accuracy'): return float(np.mean(values(model,split,field)))
    def summary(xs,percent=False):
        scale=100 if percent else 1
        return f'{np.mean(xs)*scale:.3f} ± {np.std(xs,ddof=1)*scale:.3f}'
    def latency(model):
        return [next(t['median_ms'] for t in timings if t['seed']==s and t['model']==model and t['scope']=='continuation_batch_1') for s in SEEDS]
    strongest=max(MAIN[:3],key=lambda m:mean(m,'validation'))
    intervals={}
    for split in ['role','compositional']:
        intervals[split]={}
        for comparison in MAIN[:3]+['lplm_ablated']:
            delta=np.array(values('lplm_full',split))-values(comparison,split)
            intervals[split][comparison]=paired_interval(delta)
    (out/'confidence_intervals.json').write_text(json.dumps(dict(strongest_validation_baseline=strongest,intervals=intervals),indent=2)+'\n')
    plt.rcParams.update({'figure.dpi':140,'font.size':10})
    def save(name):
        plt.tight_layout();plt.savefig(out/'charts'/f'{name}.png');plt.close()
    x=np.arange(len(MAIN)); width=.36
    plt.figure(figsize=(9,4))
    for j,split in enumerate(['role','compositional']):
        ys=[values(m,split) for m in MAIN]
        plt.bar(x+(j-.5)*width,[np.mean(y) for y in ys],width,yerr=[np.std(y,ddof=1) for y in ys],label=split,capsize=3)
    plt.xticks(x,[LABELS[m] for m in MAIN]);plt.ylabel('Exact event accuracy');plt.ylim(0,1.08);plt.legend();save('accuracy_by_model')
    plt.figure(figsize=(9,4))
    for m in MAIN:
        ys=[mean(m,f'depth_{d}') for d in [1,2,4,8]]
        plt.plot([1,2,4,8],ys,'s--' if m=='positional' else 'o-',
                 linewidth=4 if m=='positional' else 1.8, label=LABELS[m])
    plt.plot([1,2,4,8],[np.mean([q['query_accuracy'] for q in queries if q['model']=='lplm_full' and q['depth']==d]) for d in [1,2,4,8]],'k--',label='Typed query (separate task)')
    plt.xlabel('Requested transfer depth');plt.ylabel('Accuracy');plt.ylim(0,1.08);plt.xticks([1,2,4,8]);plt.legend(fontsize=8);save('accuracy_by_depth')
    plt.figure(figsize=(8,4))
    models=['lplm_full','lplm_ablated','lplm_perturbed','lplm_oracle']
    for j,split in enumerate(['role','compositional']):
        ys=[values(m,split) for m in models]
        plt.bar(np.arange(4)+(j-.5)*width,[np.mean(y) for y in ys],width,yerr=[np.std(y,ddof=1) for y in ys],label=split,capsize=3)
    plt.xticks(np.arange(4),[LABELS[m] for m in models]);plt.ylabel('Exact event accuracy');plt.ylim(0,1.08);plt.legend();save('graph_ablation')
    plt.figure(figsize=(8,4))
    for m in MAIN:
        plt.scatter(np.mean(latency(m)),mean(m,'compositional'),s=65,label=LABELS[m])
    plt.xscale('log');plt.xlabel('Raw-text CPU batch-1 median latency (ms; log scale)');plt.ylabel('Compositional exact accuracy');plt.legend();save('latency_accuracy')
    plt.figure(figsize=(8,4))
    for m in MAIN:
        plt.plot(SEEDS,values(m,'compositional'),'s--' if m=='positional' else 'o-',
                 linewidth=4 if m=='positional' else 1.8,label=LABELS[m])
    plt.xticks(SEEDS);plt.xlabel('Independent data/training seed');plt.ylabel('Compositional exact accuracy');plt.ylim(0,1.08);plt.legend();save('accuracy_across_seeds')
    manifest=json.loads((out/'manifest.json').read_text()); env=json.loads((out/'environment.json').read_text())
    env['sources']['relational_necessity/report.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    lines=['# LPLM Experiment 2 — Relational Necessity','',
        f'Five independent data/training seeds: {SEEDS}. CPU only. Baseline selection uses mean validation exact accuracy: **{LABELS[strongest]}**. No test labels select checkpoints, slots, hyperparameters, or comparator.','',
        '## Observed answer','',
        f'Parsed LPLM compositional exact accuracy is **{100*mean("lplm_full","compositional"):.2f}%**; positional accuracy is **{100*mean("positional","compositional"):.2f}%**; lexical accuracy is **{100*mean("lexical","compositional"):.2f}%**. '
        'Role labels affect this LPLM, but these restricted-grammar results do not establish that a predicate graph is necessary. The positional model learns the sufficient copy positions from the same supervision.','',
        '## Design and controls','',
        f'Each seed has {manifest["partitions"][str(SEEDS[0])]["sizes"]}. Role sensitivity has 2,048 matched pairs per seed (4,096 sentences); compositional testing has 1,536 pairs (3,072 sentences). The output is the complete tuple (predicate class, agent ID, theme ID), in the existing [10,66,25] domain. READ and INSPECT have no other required roles in this experiment. GIVE→READ and SHOW→INSPECT are deterministic synthetic continuation laws learned from labels, not logical entailments.','',
        'Sixteen names and eight objects are sampled from the existing lexicon for each seed. Rotating each name through every permitted circular offset gives exactly balanced agent, recipient, object and predicate frequencies. Every pair has identical token multiplicities, including distractors, but different correct agents. Names and objects are balanced conditional on predicate and surface position; no frequency-only predictor can get both swapped members right. Role and validation splits reuse training-domain combinations with new full templates. Compositional targets use reserved circular distances 4/5/6, absent in either direction anywhere in training; train-domain distances are 1/2/3/7. Both directions of every pair remain in one partition.','',
        'Full abstract templates are disjoint: train SLEEP/RAIN/SLEEP/RAIN; validation RAIN/SLEEP/RAIN/SLEEP; role SLEEP/SLEEP/RAIN/RAIN; compositional RAIN/RAIN/SLEEP/SLEEP, each followed by GIVE or SHOW with optional red modifier. All use the same numbers of each primitive and the same lengths; test positions are within trained Transformer positions. This tests held-out context ordering and entity combinations, not unseen primitive grammar. audit() checks uniqueness, disjointness, marginal balancing, familiar vocabulary, and held-out combinations. Data, graphs and hashes are saved in data/ and manifest.json.','',
        'The lexical comparator is multinomial Naive Bayes over unordered token counts with three categorical heads (add-one smoothing). The positional comparator learns last-clause verb-conditioned absolute and end-relative copy slots by training-label agreement and learns predicate frequencies with alpha=0.5. It receives no graphs or semantic roles. Its last-event prior is shared with the existing LPLM; it is an intentionally strong minimal statistical comparator, not a general parser. The Transformer is the existing randomly initialized single block, d=64, four heads, FF=128, three output heads; AdamW lr=.003, batch 128, four CPU threads. '
        f'It runs {manifest["epochs"]} epochs with earliest-best validation checkpoint selection. Each seed initializes weights and batch ordering independently. All five configurations see identical training and evaluation rows for continuation prediction.','',
        'The full LPLM reuses the existing Lana parser, trainer, graph matching, binding, substitution, context selection and generation. It learns continuation counts conditional on predicate and modifier, copies recipient/theme from the last event, and separately derives declared GIVE receipt facts. That receipt rule does not choose continuation predictions. No language semantics, VM, compiler, old source files, or old results were changed. Experiment-specific dispatch is model.lana.','',
        'Explicit parsing is an architectural choice that can remove work from prediction. A useful architecture does not have to learn every operation from scratch. Here parsing identifies the recipient; the continuation mechanism separately chooses that recipient as the next agent. The experiment evaluates the resulting behavior and cost. Calling these operations fixed identifies where the behavior comes from; it does not disqualify the design. A positional tie limits the demonstrated graph-specific advantage on this grammar, and does not settle novelty or usefulness in other settings.','',
        'Ablation independently exchanges agent/recipient role labels per GIVE/SHOW event using SHA256(seed,text,event index) fair bits, without using targets. Nodes, node order, event order, edge endpoints, edge count, unlabelled topology, and per-event role-label multisets stay identical. This is stochastic loss of role information; it intentionally leaves about half of roles intact. The ablated learner is retrained on corrupted training graphs with the same examples, label budget, alpha and update procedure; evaluation applies independent per-input corruption. Full-trained inference-time corruption is a separate condition. Role selection is supplied by the architecture, so retraining the frequency table cannot repair corrupted bindings. This intervention tests the binding mechanism; it does not test whether that mechanism was learned. Graph node order retains an unused side channel: this implementation reads explicit role labels rather than inferring roles from insertion order.','',
        'Oracle predictions bypass parsing and use independently generated input-only graphs. Parsed predictions run the real Lana parser. Passive and prepositional dative probes (32/seed) are retained and counted as failures where unsupported; their oracle results are shown separately. Unsupported Transformer vocabulary is an explicit failed prediction because the reused encoder has no unknown-token representation. No raw-text model sees oracle graphs, events, flips, answers, or targets during prediction.','',
        '## Continuation accuracy and likelihood','',
        'Mean ± sample SD over five seeds. Accuracies are percentages; joint NLL is in nats. Every complete-tuple distribution is mixed with epsilon=1e-6 uniform mass over the same output domain. LPLM/positional binding distributions are point masses, Transformer heads and lexical heads are factored. Unsupported outputs receive zero pre-mixture mass and count as wrong. These are tuple likelihoods, not language perplexities.','',
        '| Split | Model | Exact % | Binding % | Both pair members % | Correct agent change % | Incorrectly unchanged % | NLL |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    allmodels=MAIN+['lplm_oracle','lplm_perturbed','lplm_ablated_oracle']
    for split in ['role','compositional']:
        for m in allmodels:
            fields=['exact_accuracy','binding_accuracy','pair_exact_accuracy','correct_participant_change','unchanged_prediction_rate']
            lines.append('| '+ ' | '.join([split,LABELS[m]]+[summary(values(m,split,f),True) for f in fields]+[summary(values(m,split,'nll'))])+' |')
    lines+=['','## Paired effects','',
        'Two-sided 95% Student t intervals over five independent seed-level paired differences (df=4). Examples within a seed are not treated as independent replicates. Baseline is fixed using validation mean; all comparator effects are shown so selection is inspectable. Intervals are conditional on this synthetic generator and five seeds, with no multiple-comparison adjustment.','',
        '| Split | Full minus comparator | Mean percentage points | SD | 95% CI |','| --- | --- | ---: | ---: | --- |']
    for split in intervals:
        for m,r in intervals[split].items():
            lines.append(f'| {split} | {LABELS[m]} | {100*r["mean"]:.3f} | {100*r["sd"]:.3f} | [{100*r["low"]:.3f}, {100*r["high"]:.3f}] |')
    primary = intervals['compositional'][strongest]
    graph_effect = intervals['compositional']['lplm_ablated']
    lines += ['', f'Primary ΔA = full − strongest validation-selected non-graph baseline: **{100*primary["mean"]:.3f} percentage points**, paired 95% CI [{100*primary["low"]:.3f}, {100*primary["high"]:.3f}]. ΔA_graph = full − retrained ablated: **{100*graph_effect["mean"]:.3f} points**, CI [{100*graph_effect["low"]:.3f}, {100*graph_effect["high"]:.3f}].']
    lines+=['','## Per-seed continuation results','',
        '| Seed | Model | Role exact % | Role member 0 % | Role member 1 % | Compositional exact % | NLL |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for seed in SEEDS:
        for m in allmodels:
            role=next(r for r in metrics if r['seed']==seed and r['model']==m and r['split']=='role')
            comp=next(r for r in metrics if r['seed']==seed and r['model']==m and r['split']=='compositional')
            lines.append(f'| {seed} | {LABELS[m]} | {100*role["exact_accuracy"]:.3f} | {100*role["swap_0_accuracy"]:.3f} | {100*role["swap_1_accuracy"]:.3f} | {100*comp["exact_accuracy"]:.3f} | {comp["nll"]:.4f} |')
    lines+=['','## Multi-hop: two separate objectives','',
        'Each depth has 256 new examples/seed, a simple GIVE chain on one object, an irrelevant SHOW on the same object, and a GIVE on a different object. Clauses are shuffled so the answer is not necessarily in the last clause. Query: starting at A, follow exactly d uniquely matching GIVE(agent=current, recipient=next, theme=X) events; who is reached? At depth one this is who received X from A. At greater depths it is an explicit bounded event-path question, not ownership, causation, transitive receipt from A, or a predicted future. A typed join requires predicate, agent identity and theme at every step, rejects branching/missing matches and event reuse, and retains supporting edge IDs. Negative tests include wrong predicate, wrong theme, branching and cycles. Paths ignore text order by the declared query meaning; no chronology claim is made.','',
        'The query routine is new experiment-specific orchestration of existing graph.match; it is deterministic and not trained. Raw baselines have no separately trained query decoder, so query comparisons are only full/ablated/oracle diagnostics. Their continuation-agent score is not mislabeled as query accuracy. The shared probabilistic task instead predicts READ by the terminal chain recipient and the chain theme; all frozen models see the same contexts. Training only supervises last-event continuation, so this is an out-of-distribution depth stress test and cannot establish matched-training superiority. In particular, the existing LPLM has no learned chain-composition prediction rule.','',
        '| Depth | Model | Continuation exact % | Binding % | Typed query % (separate task) | Query median ms |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for depth in [1,2,4,8]:
        for m in allmodels:
            qs=[q for q in queries if q['model']==m and q['depth']==depth]
            qacc=summary([q['query_accuracy'] for q in qs],True) if qs else 'N/A'
            qt=summary([q['median_ms'] for q in qs]) if qs else 'N/A'
            lines.append(f'| {depth} | {LABELS[m]} | {summary(values(m,f"depth_{depth}"),True)} | {summary(values(m,f"depth_{depth}","binding_accuracy"),True)} | {qacc} | {qt} |')
    lines+=['','## Parser diagnostics','',
        '| Model | Alternative-surface exact % (all 32 probes/seed) |','| --- | ---: |']
    for m in allmodels: lines.append(f'| {LABELS[m]} | {summary(values(m,"surface_probe"),True)} |')
    lines+=['',
        'Supported active-form parsed/oracle equality and the unsupported-versus-oracle probe gap isolate the parser boundary. Alternative surface failures are not excluded from a hidden supported-only denominator. These probes are reported as their own stratum; they are not silently mixed into the primary role/compositional populations.','',
        '## CPU cost and memory','',
        f'Host: {env["platform"]}; Python {env["python"].split()[0]}; PyTorch {env["torch"]}; four Torch threads. Each seed/model trains in a fresh process. Training wall time includes validation for the Transformer and sampled RSS instrumentation for all models. Constructors and Lana compilation are excluded and not called training time. Warm batch-1 inference includes tokenization/parsing, IPC, JSON/model ingress, graph operations or neural evaluation, tuple scoring preparation, and continuation rendering. Oracle rows exclude parsing. Three warmups and {manifest["repeats"]} repetitions; individual timings retained in timings.json. No GPU job runs.','',
        'RSS includes the common Python/PyTorch harness and Lana worker where applicable; sampled process-tree RSS can miss short spikes and double-count shared pages. OS self peak is exact process high-water but excludes the worker. Peak-above-baseline is not isolated model memory. memory.csv and each run retain training sampled peaks, per-condition sampled inference peaks, and OS self peaks. Oracle and perturbed conditions reuse the worker within each model job, so their RSS also reflects earlier requests and allocator caches. Latency is timed separately from memory polling. Training is instrumented, so training times include polling overhead. No architecture-wide memory ratio is inferred.','',
        '| Model | Fit wall s | Raw-text median ms | p95 ms | Sampled inference tree peak MiB |','| --- | ---: | ---: | ---: | ---: |']
    for m in allmodels:
        ts=[t for t in timings if t['model']==m and t['scope']=='continuation_batch_1']
        lines.append(f'| {LABELS[m]} | {summary([t["training_seconds"] for t in ts])} | {summary([t["median_ms"] for t in ts])} | {summary([t["p95_ms"] for t in ts])} | {summary([t["sampled_process_tree_peak_rss_bytes"]/2**20 for t in ts])} |')
    lines+=['','## Interpretation','',
        f'1. **Lexical baseline:** full LPLM is {100*(mean("lplm_full","compositional")-mean("lexical","compositional")):.2f} percentage points ahead on compositional complete events. Unordered statistics cannot resolve matched role swaps; their identical inputs impose a 50% per-sentence upper bound and 0% both-members accuracy for a deterministic model.','',
        f'2. **Positional baseline:** full LPLM minus positional is {100*(mean("lplm_full","compositional")-mean("positional","compositional")):.2f} points. This study does not establish an accuracy gain over the strongest simpler raw-text representation.','',
        f'3. **Role corruption:** retrained ablation loses {100*(mean("lplm_full","compositional")-mean("lplm_ablated","compositional")):.2f} points; inference-only corruption loses {100*(mean("lplm_full","compositional")-mean("lplm_perturbed","compositional")):.2f} points. Explicit role labels causally affect this implementation. Retraining preserves predicate counts because the count learner does not train participant copying.','',
        f'4. **Composition:** full LPLM binds held-out familiar-entity combinations at {100*mean("lplm_full","compositional","binding_accuracy"):.2f}%. This demonstrates generalization through explicit role binding. Learning the binding operation from scratch is not a requirement for that architectural result; the positional comparator tests whether graph representation adds an advantage on these examples.','',
        f'5. **Depth:** full typed-query mean accuracy at depths 1/2/4/8 is '+ '/'.join(f'{100*np.mean([q["query_accuracy"] for q in queries if q["model"]=="lplm_full" and q["depth"]==d]):.2f}%' for d in [1,2,4,8])+'. Full continuation exact accuracy is '+ '/'.join(f'{100*mean("lplm_full",f"depth_{d}"):.2f}%' for d in [1,2,4,8])+'. Successful joins do not imply successful probabilistic prediction; the existing predictor only reads the final surface event.','',
        f'6. **Cost:** full parsed inference averages {np.mean(latency("lplm_full")):.4f} ms versus positional {np.mean(latency("positional")):.4f} ms and Transformer {np.mean(latency("transformer")):.4f} ms across seed medians. The measured accuracy gain over lexical may matter if a bag of words is the only alternative; it does not justify the extra cost over the positional comparator on this grammar. No broad deployment-cost conclusion follows.','',
        '7. **Responsible component:** fixed grammar parsing plus role-based participant copying accounts for role sensitivity and held-out binding. The learned frequency table selects continuation predicates. Separately, typed joins account for deterministic depth-query correctness. The existing probabilistic predictor does not consume those joins or receipt conclusions. Ablation demonstrates use of role labels, while the positional tie prevents attributing unique predictive information to graph storage or relational inference. This is evidence about explicit representation in a restricted synthetic domain, not overall language-model superiority.','',
        'Five seeds characterize variability for this task, not all language tasks. Deterministic labels remove the earlier experiment’s 0.75 sampling ceiling. There is no pretrained model, hyperparameter sweep, energy measurement, free-form language test, negative/ambiguous query prevalence estimate, or GPU optimization. Multi-hop distractors have distinct typed roles/themes and no competing valid GIVE chain; harder ambiguous worlds would need a different task contract. The Transformer receives raw-token supervision while LPLM includes hand-written grammar and copy knowledge.','',
        '## Inference traces','',
        'paired_examples.json retains swapped sentences, expected/predicted complete tuples, predicates, role bindings, supporting edge IDs, receipt rule matches, oracle graphs, and depth-query joins for every seed and condition. Trace annotations come from actual Lana execution.']
    examples=json.loads((out/'paired_examples.json').read_text())
    for m in ['lplm_full','lplm_ablated']:
        ex=next(e for e in examples if e['model']==m and e['split']=='role')
        trace=ex['trace']; ctx=trace.get('context',{})
        lines+=['',f'**{LABELS[m]} seed {ex["seed"]}:** `{ex["text"]}`',
                f'Expected `{ex["expected_sentence"]}`; predicted `{ex["sentence"]}`. '
                f'Predicate/modifier `{ctx.get("key")}`, agent `{ctx.get("actor")}`, theme `{ctx.get("theme")}`, '
                f'support `{ctx.get("support")}`. Separate matched receipt rules: `{json.dumps(trace.get("derived",[]))}`.']
    lines+=['','## Figures','']
    for name in ['accuracy_by_model','accuracy_by_depth','graph_ablation','latency_accuracy','accuracy_across_seeds']:
        lines += [f'![{name.replace("_"," ")}](charts/{name}.png)','']
    lines+=['## Reproduction','',
        'From the repository root: `bash experiments/lplm/run_relational_necessity.sh`. Uses the existing .venv and pinned requirements.txt; no packages are installed by the runner. Set LANA_BIN to select a compatible worker binary. The default runs the new tests, compiles only the experiment dispatch, regenerates five independent corpora, trains all 25 model/seed jobs, benchmarks, and recreates this report. Optional --epochs/--repeats change the recorded budget (minimum 1/5).','',
        'metrics.csv contains per-seed per-condition scores and both swap-member accuracies. ablation_results.csv isolates graph conditions. scaling_results.csv includes actual depth continuation and typed-query timings; N/A query rows for baselines are intentionally absent. runs/ contains checkpoint/training histories and raw measurements. environment.json hashes the executable and sources and records dirty-tree provenance; manifest.json hashes each full partition. Previous data/, results/ and Lana implementation remain separate. tests.txt retains the executed automated suite.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
