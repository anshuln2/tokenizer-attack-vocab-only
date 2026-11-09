import json
from pathlib import Path
import random
import tempfile
import unittest
from contextlib import chdir
from unittest.mock import patch
from collections import Counter

import tokenizers
from tokenizers import Tokenizer, models

from infer_mixture import (classify_token, count_selected_merges, estimate,
                           evaluate, model_merges, selected_frequencies,
                           select_tail, solve_constraints, classify_token_scripts,
                           solve_multilingual_constraints, estimate_multilingual, monolingual_profile)
from utils import bytes_to_unicode
from utils import train_tokenizer_or_dump_frequencies


def encoded(text):
    mapping = bytes_to_unicode()
    return ''.join(mapping[b] for b in text.encode('utf-8'))


class MixtureInferenceTests(unittest.TestCase):
    def test_larger_reference_model_prefix_matches_fresh_training(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            rng = random.Random(19)
            source = root/'reference.txt'
            source.write_text('\n'.join(''.join(rng.choices('abcdeабвгд', k=rng.randint(3, 16)))
                                        for _ in range(1000))+'\n')
            full, _ = monolingual_profile([source], 300, root/'full_cache')
            full_path = root/'full.json'
            full.save(str(full_path))
            for size in [30, 80, 150]:
                fresh, _ = monolingual_profile([source], size, root/'fresh_cache')
                reused, _ = monolingual_profile([source], size, root/'prefix_cache', pretrained=full_path)
                self.assertEqual(fresh.get_vocab(), reused.get_vocab())
                self.assertEqual(model_merges(fresh), model_merges(reused))

    def test_multilingual_classification_and_exact_simplex(self):
        scripts = {'en': 'LATIN', 'ru': 'CYRILLIC', 'el': 'GREEK', 'he': 'HEBREW'}
        for word, lang in [('hello', 'en'), ('слово', 'ru'), ('λέξη', 'el'), ('שלום', 'he')]:
            self.assertEqual(classify_token_scripts(encoded(word), scripts), lang)
        self.assertEqual(classify_token_scripts(encoded('abcя'), scripts), 'mixed')
        truth = dict(zip(scripts, [.1, .2, .3, .4]))
        frequencies = {lang: {'in': [.0001 / weight], 'out': [.0001 / weight]}
                       for lang, weight in truth.items()}
        result = solve_multilingual_constraints(frequencies)
        for solution in result.values():
            self.assertEqual(solution['status'], 'feasible')
            self.assertEqual(solution['constraints'], 12)
            self.assertAlmostEqual(sum(solution['estimate'].values()), 1)
            self.assertLess(solution['total_linear_slack'], 1e-10)
            for lang, weight in truth.items():
                self.assertAlmostEqual(solution['estimate'][lang], weight, places=7)

    def test_multilingual_solver_matches_binary_objectives(self):
        for ai, ao, bi, bo in [([1], [3], [1], [3]), ([1], [1], [1], [3]),
                              ([1, 1, 1], [1], [1], [3]),
                              ([.04], [.03], [.08], [.06]), ([.01, .03], [.04], [.05], [.06, .02])]:
            multi = solve_multilingual_constraints({'A': {'in': ai, 'out': ao}, 'B': {'in': bi, 'out': bo}})
            for name, solution in multi.items():
                binary = solve_constraints(ai, ao, bi, bo, objective=name)
                self.assertEqual(solution['status'], binary['status'])
                if name == 'linear_slack':
                    self.assertAlmostEqual(solution['total_linear_slack'], binary['total_linear_slack'], places=7)
                    self.assertGreaterEqual(solution['estimate']['A'], binary['optimal_alpha_lower']-1e-7)
                    self.assertLessEqual(solution['estimate']['A'], binary['optimal_alpha_upper']+1e-7)
                else:
                    self.assertAlmostEqual(solution['mean_squared_hinge'], binary['mean_squared_hinge'], places=8)
                    if binary['status'] == 'conflicting':
                        self.assertAlmostEqual(solution['estimate']['A'], binary['estimate'], places=6)

    def test_multilingual_missing_candidates_abstain(self):
        result = solve_multilingual_constraints({'en': {'in': [1], 'out': [1]},
                                                 'ru': {'in': [], 'out': [1]},
                                                 'el': {'in': [1], 'out': [1]}})
        for solution in result.values():
            self.assertIsNone(solution['estimate'])
            self.assertEqual(solution['missing_candidate_languages'], ['ru'])

    def test_explicit_training_weights_reject_invalid_mixtures(self):
        from click.testing import CliRunner
        from train_mixed_tokenizer import main as train_main
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            for weights in ['.2,.3', '.2,.3,.4', '.2,-.1,.9', 'nan,.5,.5']:
                result = CliRunner().invoke(train_main, ['--output_dir', directory,
                    '--languages', 'en,ru,el', '--weights', weights])
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn('--weights', result.output)
            result = CliRunner().invoke(train_main, ['--output_dir', directory,
                '--languages', 'en,ru', '--alpha', '.5', '--weights', '.5,.5'])
            self.assertEqual(result.exit_code, 2)
            self.assertIn('--weights', result.output)

    def test_no_repeat_rejects_insufficient_data_and_repeated_saved_inputs(self):
        from click.testing import CliRunner
        from train_mixed_tokenizer import main as train_main
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            source = root / 'corpus/en/sample.txt'
            source.parent.mkdir(parents=True)
            source.write_text('hello\n')
            with patch('utils.train_tokenizer_or_dump_frequencies') as train:
                result = CliRunner().invoke(train_main, ['--corpus_dir', str(root/'corpus'),
                    '--output_dir', str(root/'too_large'), '--languages', 'en',
                    '--total_bytes', '100', '--no_repeat'])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn('repetition disabled', result.output)
                train.assert_not_called()
                saved = root / 'saved'
                saved.mkdir()
                (saved/'meta.json').write_text(json.dumps({'byte_count': {'en': 12},
                    'total_bytes': 12, 'train_files': {str(source): 2}}))
                result = CliRunner().invoke(train_main, ['--output_dir', str(saved), '--no_repeat'])
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn('repeated files', result.output)
                train.assert_not_called()

    def test_multilingual_estimator_on_exact_disjoint_word_streams(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            rng = random.Random(11)
            base = sorted({''.join(rng.choices('abcd', k=rng.randint(3, 9))) for _ in range(80)})
            text = '\n'.join(word for i, word in enumerate(base)
                             for _ in range(max(1, 80 // (i+1)))) + '\n'
            corpora, files = {}, {}
            for lang, letters in [('en', 'abcd'), ('ru', 'абвг'), ('el', 'αβγδ')]:
                corpora[lang] = root / lang
                corpora[lang].mkdir()
                path = corpora[lang] / 'sample.txt'
                path.write_text(text.translate(str.maketrans('abcd', letters)))
                files[lang] = path
            training = [files['en']] * 3 + [files['ru']] * 2 + [files['el']]
            joint = train_tokenizer_or_dump_frequencies([str(p) for p in training], vocab_size=180)
            vocab = root / 'vocab_only.json'
            vocab.write_text(json.dumps(sorted(set(joint.get_vocab()) - {'[UNK]'})))
            result = estimate_multilingual(vocab, corpora, {'en': 'LATIN', 'ru': 'CYRILLIC', 'el': 'GREEK'},
                                           cache=root / 'cache', epsilon=64, tail=8)
            weights = {lang: files[lang].stat().st_size * count for lang, count in [('en', 3), ('ru', 2), ('el', 1)]}
            total = sum(weights.values())
            solution = result['solutions']['linear_slack']
            self.assertEqual(solution['status'], 'feasible')
            for lang, weight in weights.items():
                bounds = solution['optimal_alpha_ranges'][lang]
                self.assertLessEqual(bounds['lower'], weight/total+1e-7)
                self.assertGreaterEqual(bounds['upper'], weight/total-1e-7)

    def test_script_classification_decodes_bytes_first(self):
        self.assertEqual(classify_token(encoded(' word')), 'A')
        self.assertEqual(classify_token(encoded(' слово')), 'B')
        self.assertEqual(classify_token(encoded('helloя')), 'mixed')
        self.assertEqual(classify_token(encoded(' 123!?')), 'shared')
        self.assertEqual(classify_token(encoded('字')), 'other')
        self.assertEqual(classify_token(bytes_to_unicode()[0xD0]), 'invalid_utf8')

    def test_merge_counts_include_overlapping_pairs(self):
        observed = count_selected_merges(Counter({'aaaaa': 2, 'aaab': 1}),
                                         [('a', 'a'), ('aa', 'a'), ('aaa', 'b')], {0, 1, 2})
        self.assertEqual(observed, {0: 10, 1: 3, 2: 1})

    def test_sparse_replay_matches_huggingface_prefix_models(self):
        rng = random.Random(7)
        words = Counter(''.join(rng.choices('abc', k=rng.randint(2, 20))) for _ in range(200))
        merges = [('a', 'a'), ('a', 'b'), ('aa', 'b'), ('b', 'c'),
                  ('aab', 'c'), ('aa', 'a'), ('bc', 'bc')]
        observed = count_selected_merges(words, merges, set(range(len(merges))))
        vocab = {char: i for i, char in enumerate('abc')}
        for rank, pair in enumerate(merges):
            tokenizer = Tokenizer(models.BPE(vocab=dict(vocab), merges=merges[:rank]))
            expected = 0
            for word, weight in words.items():
                tokens = tokenizer.encode(word).tokens
                expected += weight * sum(p == pair for p in zip(tokens, tokens[1:]))
            self.assertEqual(observed[rank], expected)
            vocab.setdefault(''.join(pair), len(vocab))

    def test_constraint_direction_and_normalization(self):
        result = solve_constraints([0.04], [0.03], [0.08], [0.06])
        self.assertEqual(result['status'], 'feasible')
        self.assertAlmostEqual(result['strict_lower'], 0.6)
        self.assertAlmostEqual(result['strict_upper'], 0.08 / 0.11)
        self.assertLessEqual(result['strict_lower'], 0.65)
        self.assertGreaterEqual(result['strict_upper'], 0.65)
        # Independently duplicated corpus counts cancel after byte normalization.
        doubled_a = solve_constraints([8 / 200], [6 / 200], [8 / 100], [6 / 100])
        self.assertAlmostEqual(result['estimate'], doubled_a['estimate'])

    @unittest.skipUnless(tokenizers.__version__.startswith('0.16'), 'requires cached counting fork')
    def test_reference_preprocessing_and_replay_match_native_count_export(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            source = root / 'reference.txt'
            source.write_text(('aaaaa, word 12345!\n\nРусский текст 67890.\n' * 5), encoding='utf-8')
            with chdir(root):
                mono = train_tokenizer_or_dump_frequencies([str(source)], vocab_size=90)
                merges = model_merges(mono)
                records = [{'rank': rank} for rank in range(len(merges))]
                measured = selected_frequencies(mono, [source], merges, records, source.stat().st_size)
                mono.model.save(str(root))
                replay = train_tokenizer_or_dump_frequencies([str(source)], vocab_size=90)
                counts_dir = root / 'native_counts'
                counts_dir.mkdir()
                replay.model.save(str(counts_dir))
            snapshots = json.loads((counts_dir / 'all_pair_counts.json').read_text())
            cumulative = {}
            for rank, pair in enumerate(merges):
                cumulative.update(snapshots[rank])
                self.assertEqual(measured[rank]['count'], cumulative.get(' '.join(pair), 0))

    def test_conflicts_remain_visible(self):
        result = solve_constraints([1], [3], [1], [3])
        self.assertEqual(result['status'], 'conflicting')
        self.assertEqual(result['strict_lower'], 0.75)
        self.assertEqual(result['strict_upper'], 0.25)
        self.assertAlmostEqual(result['estimate'], 0.5)
        self.assertGreater(result['mean_squared_hinge'], 0)

    def test_linear_slack_uses_frequency_residuals_and_exposes_flat_minima(self):
        # Both constraints have slope magnitude 4: any alpha in [.25, .75]
        # has total slack 2. Reporting a single optimizer would hide this.
        flat = solve_constraints([1], [3], [1], [3], objective='linear_slack')
        self.assertEqual(flat['status'], 'conflicting')
        self.assertEqual((flat['optimal_alpha_lower'], flat['optimal_alpha_upper']), (.25, .75))
        self.assertAlmostEqual(flat['total_linear_slack'], 2)
        # The lower inequality now has twice the slope of the upper one.
        weighted = solve_constraints([1], [1], [1], [3], objective='linear_slack')
        self.assertEqual(weighted['optimal_alpha_lower'], .75)
        self.assertEqual(weighted['optimal_alpha_upper'], .75)
        self.assertAlmostEqual(weighted['total_linear_slack'], .5)
        # Squared normalized violations use different weights and a different penalty.
        self.assertAlmostEqual(solve_constraints([1], [1], [1], [3])['estimate'], .625)

    def test_linear_slack_matches_exhaustive_piecewise_objective(self):
        rng = random.Random(23)
        for _ in range(40):
            ai, ao, bi, bo = [[rng.randint(0, 10) / 1000 for _ in range(3)] for _ in range(4)]
            result = solve_constraints(ai, ao, bi, bo, objective='linear_slack')
            def loss(alpha):
                return (sum(max(0, (1-alpha)*b - alpha*a) for a in ai for b in bo)
                        + sum(max(0, alpha*a - (1-alpha)*b) for a in ao for b in bi))
            points = sorted({0., 1., *result['lower_thresholds'], *result['upper_thresholds']})
            losses = [loss(x) for x in points]
            best = min(losses)
            minimizers = [x for x, value in zip(points, losses) if abs(value-best) < 1e-14]
            self.assertAlmostEqual(result['total_linear_slack'], best)
            self.assertAlmostEqual(loss(result['estimate']), best)
            self.assertAlmostEqual(result['optimal_alpha_lower'], min(minimizers))
            self.assertAlmostEqual(result['optimal_alpha_upper'], max(minimizers))

    def test_linear_slack_exact_interval_and_missing_evidence(self):
        result = solve_constraints([.04], [.03], [.08], [.06], objective='linear_slack')
        self.assertEqual(result['status'], 'feasible')
        self.assertAlmostEqual(result['optimal_alpha_lower'], .6)
        self.assertAlmostEqual(result['optimal_alpha_upper'], .08/.11)
        self.assertAlmostEqual(result['total_linear_slack'], 0)
        missing = solve_constraints([], [1], [1], [1], objective='linear_slack')
        self.assertIsNone(missing['estimate'])
        with self.assertRaises(ValueError):
            solve_constraints([-1], [1], [1], [1], objective='linear_slack')

    def test_missing_evidence_has_no_fabricated_estimate(self):
        result = solve_constraints([], [1], [1], [1])
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertIsNone(result['estimate'])

    def test_tail_selection_uses_membership_before_frequency(self):
        merges = [('a', 'a'), ('aa', 'a'), ('aaa', 'a'), ('aaaa', 'a')]
        included, excluded, diagnostic = select_tail(
            merges, {'a': 0, 'aa': 1, 'aaa': 2, 'aaaa': 3, 'aaaaa': 4},
            {'a', 'aa', 'aaaa'}, 'A', 3, 10, 2, 'LATIN', 'CYRILLIC')
        self.assertEqual([r['token'] for r in included], ['aa', 'aaaa'])
        self.assertEqual([r['token'] for r in excluded], ['aaa', 'aaaaa'])
        self.assertEqual(diagnostic['prefix_missing_tokens'], 1)
        self.assertTrue(all('frequency' not in r for r in included + excluded))

    def test_estimator_does_not_read_joint_truth_or_merges(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            vocab = root / 'vocab_only.json'
            vocab.write_text(json.dumps([encoded('word'), encoded('слово')]))
            for lang in ['a', 'b']:
                (root / lang).mkdir()
                (root / lang / 'source.txt').write_text('abc\n')
            mono = Tokenizer(models.BPE(vocab={'a': 0, 'b': 1, 'c': 2}, merges=[]))
            original = Path.read_bytes
            def guarded(path):
                if path.name in {'meta.json', 'merges.txt', 'tokenizer.json'}:
                    raise AssertionError('Joint private artifact accessed')
                return original(path)
            with patch.object(Path, 'read_bytes', guarded), patch(
                    'infer_mixture.monolingual_profile', return_value=(mono, {'bytes': 4, 'saturated': True})), patch(
                    'infer_mixture.selected_frequencies', return_value=[]):
                for objective in ['squared_hinge', 'linear_slack']:
                    result = estimate(vocab, root / 'a', root / 'b', cache=root / 'cache', objective=objective)
                    self.assertEqual(result['solution']['status'], 'insufficient_evidence')
                    self.assertEqual(result['solution']['objective'], objective)
                result = estimate_multilingual(vocab, {'en': root/'a', 'ru': root/'b'},
                    {'en': 'LATIN', 'ru': 'CYRILLIC'}, cache=root/'cache')
                self.assertTrue(all(s['estimate'] is None for s in result['solutions'].values()))

    def test_exact_disjoint_source_recovers_a_valid_bound(self):
        # One word per line leaves no mergeable shared whitespace pairs.
        # Latin bytes and Cyrillic bytes are disjoint in this fixture.
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            rng = random.Random(11)
            base = sorted({''.join(rng.choices('abcd', k=rng.randint(3, 9)))
                           for _ in range(80)})
            words = [word for i, word in enumerate(base) for _ in range(max(1, 80 // (i + 1)))]
            text = '\n'.join(words) + '\n'
            files = []
            for lang, contents in [('a', text), ('b', text.translate(str.maketrans('abcd', 'абвг')))]:
                (root / lang).mkdir()
                path = root / lang / 'source.txt'
                path.write_text(contents, encoding='utf-8')
                files.append(path)
            tokenizer = train_tokenizer_or_dump_frequencies(
                [str(files[0])] * 3 + [str(files[1])], vocab_size=160)
            vocab = root / 'vocab_only.json'
            vocab.write_text(json.dumps(sorted(set(tokenizer.get_vocab()) - {'[UNK]'})))
            actual = 3 * files[0].stat().st_size / (3 * files[0].stat().st_size + files[1].stat().st_size)
            result = estimate(vocab, root / 'a', root / 'b', cache=root / 'cache', epsilon=128, tail=8)
            solution = result['solution']
            self.assertEqual(solution['status'], 'feasible', solution)
            self.assertLessEqual(solution['strict_lower'], actual + 1e-12)
            self.assertGreaterEqual(solution['strict_upper'], actual - 1e-12)
            vocab.write_text(json.dumps(list(reversed(json.loads(vocab.read_text())))))
            reordered = estimate(vocab, root / 'a', root / 'b', cache=root / 'cache', epsilon=128, tail=8)
            self.assertEqual(solution, reordered['solution'])

    def test_evaluation_saves_prediction_before_truth_and_excludes_abstentions(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            trial = root / 'runs/alpha_020/seed_0'
            trial.mkdir(parents=True)
            (trial / 'vocab_only.json').write_text('[]')
            (trial / 'meta.json').write_text(json.dumps({'byte_count': {'en': 2, 'ru': 8}}))
            prediction = {'solution': {'status': 'insufficient_evidence', 'estimate': None,
                                      'strict_lower': 0.0, 'strict_upper': 1.0},
                          'languages': {lang: {'diagnostics': {'included_candidates': 0,
                                                             'excluded_candidates': 0}}
                                        for lang in ['A', 'B']}}
            original = Path.read_text
            def guarded(path, *args, **kwargs):
                if path.name == 'meta.json':
                    self.assertTrue((root / 'output/prediction_000.json').exists())
                return original(path, *args, **kwargs)
            with patch('infer_mixture.estimate', return_value=prediction), patch.object(Path, 'read_text', guarded):
                result = evaluate(root / 'runs', root / 'reference', root / 'output')
            self.assertEqual(result['scored_trials'], 0)
            self.assertIsNone(result['mean_absolute_error'])
            self.assertIsNone(result['strict_coverage'])
            self.assertIsNone(result['trials'][0]['strict_covers_truth'])


if __name__ == '__main__':
    unittest.main()
