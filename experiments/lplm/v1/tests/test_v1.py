"""Exercise the Lana library through the real Rust CLI/bridge, without ML dependencies."""
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / 'integrations/python/src'))
from lana_integrations.bridge import BridgeRunner
sys.path.insert(0, str(ROOT))
from runner import compile_program, run_requests


def ent(identifier):
    return dict(kind='entity', id=identifier)


def val(value):
    return dict(kind='value', value=value)


def prop(predicate=0, arguments=None, event=None, time='', context=0):
    return dict(op='proposition', predicate=predicate, arguments=arguments or [],
                event=event, time=time, context=context)


def assertion(proposition=0, polarity=True, uncertain=False, source='observation'):
    return dict(op='assert', proposition=proposition, polarity=polarity, uncertain=uncertain,
                source=source, evidence='explicit test observation')


def variable(name):
    return dict(kind='variable', name=name)


def pattern(predicate, arguments=None, polarity=True):
    return dict(predicate=predicate, arguments=arguments or [], polarity=polarity)


def rule(body, head, name='test_rule'):
    return dict(op='rule', name=name, version='1', body=body, head=head)


def infer(predicate=0, context=0, limit=10000):
    return dict(op='infer', predicate=predicate, context=context, limit=limit)


def parse(text, event=None, theme=None, context=0):
    return dict(op='parse', text=text, referents={'Alice': 0, 'Bob': 1}, context=context,
                time='', source='speaker', evidence='utterance', event=event, theme=theme)


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='lplm-v1-')
        cls.binary = os.environ.get('LANA_BIN', str(REPO / 'target/lana/bin/lana'))
        cls.bytecode = Path(cls.temp.name) / 'main.labc'
        compile_program(cls.binary, cls.bytecode)
        cls.worker = BridgeRunner(cls.binary, timeout_seconds=120)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_actions(self, actions, fail=False, message=None):
        result = self.worker.run(self.bytecode, dict(actions=actions),
                                 instruction_limit=50_000_000, memory_limit_mib=256)
        if fail:
            self.assertFalse(result['ok'], result)
            if message:
                self.assertIn(message, result.get('stderr', '') + result.get('stdout', ''))
            return result
        self.assertTrue(result['ok'], result)
        return result['result']

    def test_identity_canonicalization_and_scalar_types(self):
        args = [['agent', ent(0)], ['theme', ent(1)]]
        actions = [dict(op='entity', label='Alice'), dict(op='entity', label='Alice'),
                   dict(op='predicate', name='GIVE'), dict(op='event', predicate=0),
                   dict(op='event', predicate=0), prop(arguments=args, event=0),
                   prop(arguments=list(reversed(args)), event=0), prop(arguments=args, event=1),
                   prop(arguments=[['x', val(1)]]), prop(arguments=[['x', val('1')]])]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[:5], [0, 1, 0, 0, 1])
        self.assertEqual(out[5:], [0, 0, 1, 2, 3])

    def test_bind_compose_and_query(self):
        actions = [dict(op='predicate', name='P'),
                   dict(op='bind', arguments=[], role='x', argument=val(True)),
                   dict(op='compose', left=[['x', val(True)]], right=[['y', val(None)]]),
                   prop(arguments=[['x', val(True)], ['y', val(None)]]),
                   dict(op='query', predicate=0, arguments=[['x', val(True)]], context=0)]
        out = self.run_actions(actions)['results']
        self.assertEqual(len(out[2]), 2)
        self.assertEqual([p['id'] for p in out[-1]], [0])

    def test_invalid_references_and_conflicting_bindings(self):
        prefix = [dict(op='predicate', name='P')]
        for bad in [prop(arguments=[['x', ent(0)]]), prop(event=0),
                    prop(arguments=[['x', val(1)], ['x', val(2)]]),
                    dict(op='compose', left=[['x', val(1)]], right=[['x', val(2)]])]:
            with self.subTest(bad=bad):
                self.run_actions(prefix + [bad], fail=True)

    def transfer(self):
        args = [['agent', ent(0)], ['recipient', ent(1)], ['theme', ent(2)],
                ['completed', val(True)], ['successful', val(True)]]
        source = pattern(0, [['recipient', variable('b')], ['theme', variable('x')],
                             ['completed', val(True)], ['successful', val(True)]])
        target = pattern(1, [['agent', variable('b')], ['theme', variable('x')]])
        return [dict(op='entity', label=x) for x in ['Alice', 'Bob', 'book']] + [
            dict(op='predicate', name='GIVE'), dict(op='predicate', name='RECEIVE'),
            dict(op='event', predicate=0), prop(arguments=args, event=0), assertion(),
            rule([source], target)]

    def test_sound_inference_and_provenance(self):
        out = self.run_actions(self.transfer() + [infer(1)])
        conclusion = out['results'][-1][0]
        self.assertEqual(conclusion['status'], 'accepted')
        self.assertEqual(conclusion['positive'][0]['premises'][0]['justifications'],
                         [dict(kind='assertion', assertion=0, context=0)])
        p = out['knowledge']['propositions'][conclusion['proposition']]
        self.assertEqual(p['arguments'], [['agent', ent(1)], ['theme', ent(2)]])
        self.assertEqual(p['event'], 0)

    def test_reject_cycles_unbound_variables_and_budget_exhaustion(self):
        prefix = [dict(op='predicate', name=x) for x in ['P', 'Q']]
        self.run_actions(prefix + [rule([pattern(0)], pattern(1)),
                                  rule([pattern(1)], pattern(0))], fail=True, message='cyclic rule dependency')
        self.run_actions(prefix + [rule([pattern(0)], pattern(1, [['x', variable('x')]]))], fail=True,
                         message='unbound conclusion variable')
        self.run_actions(self.transfer() + [infer(1, limit=1)], fail=True, message='reasoning budget exhausted')

    def test_failed_transfer_and_repeated_variable(self):
        actions = self.transfer()
        actions[6]['arguments'][-1][1] = val(False)
        self.assertEqual(self.run_actions(actions + [infer(1)])['results'][-1], [])
        prefix = [dict(op='predicate', name=x) for x in ['P', 'Q']]
        actions = prefix + [prop(arguments=[['a', val(1)], ['b', val(2)]]), assertion(),
                            rule([pattern(0, [['a', variable('x')], ['b', variable('x')]])], pattern(1))]
        self.assertEqual(self.run_actions(actions + [infer(1)])['results'][-1], [])

    def test_local_dispute_negative_fact_and_uncertainty(self):
        actions = self.transfer() + [dict(op='predicate', name='UNRELATED'), prop(2), assertion(1, False),
                                     infer(2), assertion(0, False), infer(0), infer(1), infer(2)]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-3][0]['status'], 'disputed')
        self.assertEqual(out[-2], [])
        self.assertEqual(out[-1][0]['status'], 'accepted')
        self.assertFalse(out[-1][0]['polarity'])
        actions = [dict(op='predicate', name='P'), prop(), assertion(uncertain=True), infer()]
        row = self.run_actions(actions)['results'][-1][0]
        self.assertEqual((row['status'], row['mode']), ('uncertain', 'B'))
        self.assertEqual(row['positive'], [])

    def test_hypothetical_snapshot_nesting_and_isolation(self):
        actions = self.transfer() + [dict(op='open_hypothetical', parent=0, limit=10000),
                                     dict(op='predicate', name='READ'), prop(2, context=1), assertion(3),
                                     infer(2, context=1), infer(2),
                                     dict(op='open_hypothetical', parent=1, limit=10000), infer(2, context=2)]
        # Snapshot roots retain GIVE; RECEIVE is rederived inside the branch.
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-4][0]['mode'], 'B')
        self.assertEqual(out[-3], [])
        self.assertTrue(out[-1][0]['hypothetical'])
        self.assertEqual(out[-1][0]['positive'][0]['kind'], 'snapshot')

    def test_context_closure_and_nesting_limit(self):
        opening = dict(op='open_hypothetical', parent=0, limit=10000)
        actions = [dict(op='predicate', name='P'), opening,
                   dict(op='close_hypothetical', context=1), prop(context=1)]
        self.run_actions(actions, fail=True)
        actions = [dict(op='open_hypothetical', parent=i, limit=10000) for i in range(9)]
        self.run_actions(actions, fail=True)

    def test_revision_independent_support_and_recovery(self):
        actions = self.transfer() + [infer(1), assertion(1), assertion(0, False), infer(1),
                                     dict(op='withdraw', assertion=1, source='audit', evidence='independent report withdrawn'),
                                     infer(1), dict(op='resolve_dispute', proposition=0, keep=[0], source='audit', evidence='verified recording'),
                                     infer(1), dict(op='inspect_evidence', proposition=0, limit=10000)]
        out = self.run_actions(actions)['results']
        self.assertEqual(len(out[-6][0]['positive']), 1)
        self.assertEqual(out[-4], [])
        self.assertEqual(out[-2][0]['status'], 'accepted')
        self.assertEqual(len(out[-1]['assertions']), 2)
        self.assertFalse(out[-1]['assertions'][1]['active'])
        self.assertEqual(len(out[-1]['resolutions']), 2)

    def test_local_cache_replay_and_snapshot_survives_revision(self):
        actions = self.transfer() + [dict(op='predicate', name='UNRELATED'), prop(2), assertion(1),
                                     infer(1), infer(2), dict(op='stats'),
                                     dict(op='open_hypothetical', parent=0, limit=10000),
                                     assertion(0, False), infer(2), dict(op='stats'), infer(1), infer(1, context=1)]
        a = self.run_actions(actions)
        b = self.run_actions(actions)
        self.assertEqual(a, b)
        out = a['results']
        self.assertEqual(out[-4][0]['status'], 'accepted')
        self.assertEqual(out[-3]['evaluations'], out[-7]['evaluations'])
        self.assertEqual(out[-2], [])
        self.assertEqual(out[-1][0]['status'], 'accepted')

    def test_invalid_resolution(self):
        actions = [dict(op='predicate', name='P'), prop(), assertion(), assertion(polarity=False)]
        self.run_actions(actions + [dict(op='resolve_dispute', proposition=0, keep=[0, 1], source='audit', evidence='conflict')], fail=True)

    def test_language_identity_negation_and_generation(self):
        actions = [dict(op='entity', label=n) for n in ['Alice', 'Bob']] + [
            parse('Alice gave Bob a book.'), parse('Alice gave Bob a book.'),
            parse('Alice did not give Bob that book.', event=0, theme=2), infer(),
            dict(op='generate', proposition=0, limit=10000),
            dict(op='generate', proposition=1, limit=10000)]
        out = self.run_actions(actions)
        self.assertEqual(len(out['knowledge']['entities']), 4)
        self.assertEqual(out['results'][2]['proposition'], out['results'][4]['proposition'])
        self.assertEqual(out['results'][-2]['status'], 'disputed')
        self.assertTrue(out['results'][-2]['sentence'].startswith('Disputed whether:'))
        self.assertEqual(out['results'][-1]['sentence'], 'Alice gave Bob that book.')

    def test_unsupported_language_does_not_change_knowledge(self):
        out = self.run_actions([parse('Alice saw Bob.'), parse('Alice gave Bob a book. Bob read it.')])
        self.assertEqual(out['knowledge']['entities'], [])
        self.assertEqual(out['knowledge']['assertions'], [])
        self.assertTrue(all(r['status'] == 'unsupported' for r in out['results']))
        self.run_actions([parse('Alice gave Bob a book.')], fail=True)

    def test_explicit_uncertainty_and_unknown_language(self):
        actions = [dict(op='entity', label=n) for n in ['Alice', 'Bob']] + [
            parse('Alice may have given Bob a book.'),
            dict(op='generate', proposition=0, limit=10000), prop(0),
            dict(op='generate', proposition=1, limit=10000)]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-3]['status'], 'uncertain')
        self.assertEqual(out[-1]['status'], 'unknown')
        self.assertNotIn('probability', out[-3])

    def learning_actions(self):
        return [dict(op='entity', label=n) for n in ['Alice', 'Bob']] + [
            parse('Alice gave Bob a book.'), parse('Bob read that book.', theme=2),
            parse('Alice gave Bob a cup.'), dict(op='model')]

    def test_learned_distribution_conditioning_and_no_fact_promotion(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        actions = self.learning_actions() + [update, update,
            dict(update, target=2), dict(op='predict_next', model=0, history=[0], condition='next'),
            dict(op='predict_next', model=0, history=[0], condition='different')]
        out = self.run_actions(actions)
        prediction = out['results'][-2]
        self.assertEqual(sorted(c['probability'] for c in prediction['candidates']), [1/3, 2/3])
        self.assertAlmostEqual(sum(c['probability'] for c in prediction['candidates']), 1)
        self.assertTrue(all(c['status'] == 'predicted' for c in prediction['candidates']))
        self.assertTrue(all(c['structure']['event'] is None for c in prediction['candidates']))
        self.assertTrue(all(c['structure']['time'] is None for c in prediction['candidates']))
        self.assertTrue(all('id' not in c['structure'] for c in prediction['candidates']))
        self.assertEqual(out['results'][-1]['status'], 'unknown')
        self.assertEqual(len(out['knowledge']['assertions']), 3)
        self.assertEqual(len(out['knowledge']['propositions']), 3)
        self.assertEqual(self.run_actions(actions), out)

    def test_training_rejects_disputed_or_hypothetical_observations(self):
        actions = self.learning_actions() + [assertion(0, False),
            dict(op='learn_next', model=0, history=[0], target=1, condition='next')]
        self.run_actions(actions, fail=True)
        actions = self.learning_actions() + [dict(op='open_hypothetical', parent=0, limit=10000),
            dict(op='learn_next', model=0, history=[], target=3, condition='next')]
        self.run_actions(actions, fail=True)

    def test_example_withdrawal_recounts_without_manual_training(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        predict = dict(op='predict_next', model=0, history=[0], condition='next')
        correction = dict(op='correct_example', model=0, example=0, replacement=None,
                          source='audit', evidence='duplicate observation removed')
        actions = self.learning_actions() + [update, update, dict(update, target=2), predict,
                                            correction, predict, predict]
        out = self.run_actions(actions)
        before, after, again = [result for action, result in zip(actions, out['results'])
                                if action['op'] == 'predict_next']
        self.assertEqual(sorted(c['probability'] for c in before['candidates']), [1/3, 2/3])
        self.assertEqual([c['probability'] for c in after['candidates']], [1/2, 1/2])
        self.assertEqual(after, again)
        self.assertEqual(after['observations'], 2)
        model = out['knowledge']['models'][0]
        self.assertEqual(model['revision'], out['knowledge']['revision'])
        self.assertEqual([e['active'] for e in model['examples']], [False, True, True])
        self.assertEqual(model['examples'][0]['correction']['source'], 'audit')
        self.assertEqual(model['examples'][0]['supports'][-1]['positive'][0]['assertion'], 1)
        self.assertEqual(out['results'][6:9], [1, 2, 3])
        self.assertEqual(self.run_actions(actions), out)

    def test_example_replacement_preserves_original_and_counts_once(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        predict = dict(op='predict_next', model=0, history=[0], condition='next')
        actions = self.learning_actions() + [update, update, dict(update, target=2), predict,
            dict(op='correct_example', model=0, example=0,
                 replacement=dict(history=[0], target=2, condition='next'),
                 source='audit', evidence='corrected outcome'), predict]
        out = self.run_actions(actions)
        self.assertEqual(out['results'][-2], dict(example=0, replacement=3))
        candidates = out['results'][-1]['candidates']
        probabilities = {c['structure']['predicate']: c['probability'] for c in candidates}
        self.assertEqual(probabilities, {0: 2/3, 1: 1/3})
        model = out['knowledge']['models'][0]
        self.assertEqual(model['observations'], 3)
        self.assertEqual(model['examples'][0]['target'], 1)
        self.assertFalse(model['examples'][0]['active'])
        self.assertEqual(model['examples'][3]['supersedes'], 0)
        self.assertEqual(len(out['knowledge']['assertions']), 3)

    def test_assertion_withdrawal_recounts_distinct_matching_outcomes(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        predict = dict(op='predict_next', model=0, history=[0], condition='next')
        actions = self.learning_actions() + [parse('Bob read that book.', theme=2),
            update, dict(update, target=3), dict(update, target=2), predict,
            dict(op='withdraw', assertion=1, source='audit', evidence='report was false'), predict]
        out = self.run_actions(actions)
        self.assertEqual(sorted(c['probability'] for c in out['results'][-3]['candidates']), [1/3, 2/3])
        self.assertEqual([c['probability'] for c in out['results'][-1]['candidates']], [1/2, 1/2])
        self.assertEqual(out['knowledge']['models'][0]['observations'], 2)

    def test_recount_preserves_independent_support_and_removes_lost_derivation(self):
        predict = dict(op='predict_next', model=0, history=[], condition='next')
        actions = self.transfer() + [infer(1), dict(op='model'),
            dict(op='learn_next', model=0, history=[], target=1, condition='next'), predict,
            assertion(1, source='independent witness'),
            dict(op='withdraw', assertion=0, source='audit', evidence='giving report withdrawn'), predict,
            dict(op='withdraw', assertion=1, source='audit', evidence='witness retracted'), predict]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-3]['observations'], 1)
        self.assertEqual(out[-3]['candidates'][0]['probability'], 1)
        self.assertEqual(out[-1]['status'], 'unknown')

    def test_recount_dispute_resolution_and_polarity_change(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        predict = dict(op='predict_next', model=0, history=[0], condition='next')
        actions = self.learning_actions() + [update, dict(update, target=2), predict,
            assertion(1, False), predict,
            dict(op='withdraw', assertion=1, source='audit', evidence='negative report confirmed'), predict,
            dict(op='withdraw', assertion=3, source='audit', evidence='negative report also retracted'),
            assertion(1, uncertain=True), predict, assertion(1), predict]
        out = self.run_actions(actions)['results']
        predictions = [result for action, result in zip(actions, out) if action['op'] == 'predict_next']
        self.assertEqual([p['observations'] for p in predictions], [2, 1, 1, 1, 2])
        for prediction in predictions[1:4]:
            self.assertEqual(prediction['candidates'][0]['structure']['predicate'], 0)
        resolved = self.learning_actions() + [update, predict, assertion(1, False), predict,
            dict(op='resolve_dispute', proposition=1, keep=[1], source='audit', evidence='verified'), predict]
        out = self.run_actions(resolved)['results']
        self.assertEqual(out[-3]['status'], 'unknown')
        self.assertEqual(out[-1]['observations'], 1)

    def test_example_replacement_can_correct_history_and_condition(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        old_query = dict(op='predict_next', model=0, history=[0], condition='next')
        actions = self.learning_actions() + [update, old_query,
            dict(op='correct_example', model=0, example=0,
                 replacement=dict(history=[2], target=1, condition='corrected'),
                 source='audit', evidence='wrong preceding event'), old_query,
            dict(op='predict_next', model=0, history=[2], condition='corrected')]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-2]['status'], 'unknown')
        self.assertEqual(out[-1]['observations'], 1)

    def test_invalid_example_corrections_fail_without_partial_response(self):
        update = dict(op='learn_next', model=0, history=[0], target=1, condition='next')
        correction = dict(op='correct_example', model=0, example=0, replacement=None,
                          source='audit', evidence='correction')
        prefix = self.learning_actions() + [update]
        for change in [dict(example=-1), dict(example=9), dict(example=0.5), dict(source=''),
                       dict(evidence=''), dict(model=1), dict(replacement=False),
                       dict(replacement=dict(history=[0], target=999, condition='next'))]:
            with self.subTest(change=change):
                response = self.run_actions(prefix + [dict(correction, **change)], fail=True)
                self.assertNotIn('result', response)
                self.assertEqual(response['stdout'], '')
        self.run_actions(prefix + [correction, correction], fail=True, message='already inactive')
        self.run_actions(prefix + [assertion(1, False),
            dict(correction, replacement=dict(history=[0], target=1, condition='next'))], fail=True)
        self.run_actions(prefix + [dict(op='open_hypothetical', parent=0, limit=10000),
            dict(correction, replacement=dict(history=[], target=3, condition='next'))], fail=True)

    def test_rebuild_budget_failure_publishes_no_prediction(self):
        library = Path(self.temp.name) / 'budget' / 'v1'
        library.mkdir(parents=True, exist_ok=True)
        tokenizer = library.parent / 'lana'
        tokenizer.mkdir(exist_ok=True)
        for name in ['core.lana', 'reason.lana', 'language.lana', 'learning.lana']:
            (library / name).write_bytes((ROOT / name).read_bytes())
        for name in ['parser.lana', 'graph.lana']:
            (tokenizer / name).write_bytes((ROOT.parent / 'lana' / name).read_bytes())
        source = library / 'budget.lana'
        source.write_text('''import "./core.lana" as core;
import "./reason.lana" as reason;
import "./learning.lana" as learning;
let k = core.fresh(); core.predicate(k, "P");
core.proposition(k, 0, [], null, "", 0);
reason.assert_proposition(k, 0, true, "test", "observation", false);
let model = learning.fresh();
learning.update_model(k, model, [], 0, "next");
learning.predict_next(k, model, [], "next");
learning.update_model(k, model, [], 0, "next");
learning.rebuild(k, model, {remaining: 3});
print(json_stringify(learning.predict_next(k, model, [], "next")));
''')
        response = self.worker.run_plain(source, instruction_limit=50_000_000, memory_limit_mib=256)
        self.assertFalse(response['ok'], response)
        self.assertIn('reasoning budget exhausted', response['stderr'])
        self.assertEqual(response['stdout'], '')
        self.assertNotIn('result', response)

    def test_counterfactual_retracts_local_derivation_and_restores_snapshot(self):
        actions = self.transfer() + [dict(op='open_hypothetical', parent=0, limit=10000),
            infer(1, context=1), dict(op='assume', proposition=2, polarity=False, source='supposition', evidence='counterfactual'),
            infer(1, context=1), infer(1),
            dict(op='withdraw', assertion=1, source='supposition', evidence='assumption removed'), infer(1, context=1)]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-4], [])
        self.assertEqual(out[-3][0]['status'], 'accepted')
        self.assertEqual(out[-1][0]['status'], 'accepted')

    def test_multiple_signed_premises_respect_event_and_time(self):
        actions = [dict(op='predicate', name=n) for n in ['P', 'Q', 'R']]
        actions += [prop(0, [['x', val(4)]], time='yesterday'), assertion(),
                    prop(1, [['x', val(4)]], time='today'), assertion(1, False),
                    rule([pattern(0, [['x', variable('x')]]), pattern(1, [['x', variable('x')]], False)],
                         pattern(2, [['x', variable('x')]])), infer(2),
                    prop(1, [['x', val(4)]], time='yesterday'), assertion(2, False), infer(2)]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-4], [])
        self.assertEqual(len(out[-1][0]['positive'][0]['premises']), 2)

    def test_indexed_query_cache_bound_and_unknown_is_not_negative(self):
        actions = [dict(op='predicate', name='P'), prop(), assertion()]
        for i in range(1, 36):
            actions += [dict(op='predicate', name=f'P{i}'), prop(i), assertion(i), infer(i)]
        actions += [infer(0, limit=3), dict(op='stats'),
                    dict(op='query_relationship', predicate=0, arguments=[['absent', val(1)]], context=0, limit=3)]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-2]['cache_entries'], 32)
        self.assertEqual(out[-1], dict(status='unknown', matches=[]))

    def test_parallel_cpu_scenarios_equal_serial(self):
        requests = [dict(actions=self.transfer() + [infer(1)]), dict(actions=self.learning_actions())]
        serial = run_requests(requests, workers=1, binary=self.binary)
        parallel = run_requests(requests, workers=2, binary=self.binary)
        self.assertTrue(all(r['ok'] for r in serial + parallel))
        self.assertEqual([r['result'] for r in serial], [r['result'] for r in parallel])
        with self.assertRaises(ValueError):
            run_requests(requests, workers=0, binary=self.binary)

    def test_canonical_records_do_not_depend_on_argument_order(self):
        args = [['z', val(3)], ['a', val(1)]]
        prefix = [dict(op='predicate', name='P')]
        self.assertEqual(self.run_actions(prefix + [prop(arguments=args)]),
                         self.run_actions(prefix + [prop(arguments=list(reversed(args)))]))

    def test_prediction_history_tracks_polarity_and_dispute(self):
        actions = self.learning_actions() + [dict(op='learn_next', model=0, history=[0], target=1, condition='next'),
            assertion(0, False), dict(op='predict_next', model=0, history=[0], condition='next'),
            dict(op='withdraw', assertion=0, source='audit', evidence='negative evidence confirmed'),
            dict(op='predict_next', model=0, history=[0], condition='next')]
        out = self.run_actions(actions)['results']
        self.assertEqual(out[-3]['status'], 'unknown')
        self.assertEqual(out[-1]['status'], 'unknown')

    def test_demo_cli_and_error_exit(self):
        environment = dict(os.environ, LANA_BIN=self.binary)
        result = subprocess.run([sys.executable, str(ROOT / 'runner.py'), str(ROOT / 'demo.json')],
                                capture_output=True, text=True, timeout=120, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        response = json.loads(result.stdout)
        self.assertTrue(response['ok'])
        rows = response['result']['results']
        self.assertEqual(rows[14]['status'], 'disputed')
        self.assertEqual(rows[15], [])
        self.assertEqual(rows[20], [])
        self.assertEqual(rows[21]['sentence'], 'Bob received that book.')
        bad = Path(self.temp.name) / 'bad.json'
        bad.write_text(json.dumps(dict(actions=[dict(op='invalid')])))
        result = subprocess.run([sys.executable, str(ROOT / 'runner.py'), str(bad)],
                                capture_output=True, text=True, timeout=120, env=environment)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(json.loads(result.stdout)['ok'])

    def test_arbitrary_roles_and_library_mutation_boundary(self):
        arguments = [[f'role_{i}', val(i)] for i in range(40)]
        out = self.run_actions([dict(op='predicate', name='ARBITRARY'), prop(arguments=arguments), assertion(),
            dict(op='query_relationship', predicate=0, arguments=[arguments[37]], context=0, limit=10)])
        self.assertEqual(len(out['results'][-1]['matches'][0]['structure']['arguments']), 40)
        source = Path(self.temp.name) / 'immutability.lana'
        (source.parent / 'core.lana').write_bytes((ROOT / 'core.lana').read_bytes())
        source.write_text('''import "./core.lana" as core;
let k = core.fresh(); core.predicate(k, "P");
let arguments = [["x", {kind: "value", value: 1}]];
core.proposition(k, 0, arguments, null, "", 0);
arguments[0][1]["value"] = 2;
let rows = core.query(k, 0, [], 0);
assert(rows[0]["arguments"][0][1]["value"] == 1, "caller mutation changed proposition");
rows[0]["arguments"][0][1]["value"] = 3;
let reread = core.query(k, 0, [], 0);
assert(reread[0]["arguments"][0][1]["value"] == 1, "query exposed mutable proposition");
''')
        result = self.worker.run_plain(source)
        self.assertTrue(result['ok'], result)


if __name__ == '__main__':
    unittest.main()
