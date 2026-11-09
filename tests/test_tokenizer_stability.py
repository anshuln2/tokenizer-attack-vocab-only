import unittest

from script_examples.check_head_stability import compare_models
from script_examples.check_exact_marginals import (projection_comparison, strict_bounds, pure_words,
                                                 record_key, alpha_mixtures, write_tokenizer_prefix)


class TokenizerStabilityTests(unittest.TestCase):
    def test_alpha_sweep_weights_include_uniform_and_split_remainder(self):
        grid = [.1, .25, .5, .75, .9]
        mixtures = alpha_mixtures(grid)
        self.assertEqual(mixtures[0], ('uniform', [.25]*4))
        self.assertEqual(sorted(weights[0] for _,weights in mixtures), grid)
        for label,weights in mixtures:
            self.assertAlmostEqual(sum(weights), 1)
            self.assertEqual(weights[1:], [weights[1]]*3)
            self.assertTrue(all(w>0 for w in weights))
        for invalid in [[], [0.], [1.], [.1,.1], [float('nan')]]:
            with self.assertRaises(ValueError):
                alpha_mixtures(invalid)

    def test_exported_tokenizer_prefix_keeps_sample_and_vocabulary_only_interface(self):
        import json
        from pathlib import Path
        import tempfile
        from tokenizers import Tokenizer
        from utils import train_tokenizer_or_dump_frequencies
        from infer_mixture import model_merges
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root=Path(directory)
            text=root/'sample.txt'
            text.write_text('hello world\nhello there\nслово привет\nλέξη κόσμος\n'*20)
            native=train_tokenizer_or_dump_frequencies([str(text)],vocab_size=150)
            source=root/'full'; source.mkdir()
            native.save(str(source/'tokenizer.json'))
            metadata={'seed':7,'byte_count':{'en':text.stat().st_size},'train_files':{str(text):1}}
            (source/'meta.json').write_text(json.dumps(metadata))
            size=min(40,native.get_vocab_size())
            write_tokenizer_prefix(source,root/'prefix',size)
            cropped=Tokenizer.from_file(str(root/'prefix/tokenizer.json'))
            fresh=train_tokenizer_or_dump_frequencies([str(text)],vocab_size=size)
            self.assertEqual(cropped.get_vocab(),fresh.get_vocab())
            self.assertEqual(model_merges(cropped),model_merges(fresh))
            saved=json.loads((root/'prefix/meta.json').read_text())
            self.assertEqual(saved['train_files'],metadata['train_files'])
            self.assertEqual(saved['seed'],7)
            vocab=json.loads((root/'prefix/vocab_only.json').read_text())
            self.assertIsInstance(vocab,list)
            self.assertEqual(vocab,sorted(set(cropped.get_vocab())-{'[UNK]'}))

    def test_record_identity_follows_cleaned_text_and_preserves_word_counts(self):
        _, first = pure_words('hello, hello world!', 'en')
        _, same = pure_words('hello hello world 123.', 'en')
        self.assertEqual(record_key(first), record_key(same))
        self.assertNotEqual(record_key(first), record_key(['hello', 'world']))
        self.assertNotEqual(record_key(first), record_key(list(reversed(first))))
        self.assertIn(record_key(first)[0] >> 6, range(4))

    def test_pure_word_control_preserves_whole_words_and_multiplicities(self):
        text = 'hello hello мир mixedя 123, world! café е\u0301 ёж'
        original, english = pure_words(text, 'en')
        _, russian = pure_words(text, 'ru')
        self.assertEqual(english, ['hello', 'hello', 'world'])
        self.assertEqual(russian, ['мир', 'ёж'])
        self.assertIn('mixedя', original)
        self.assertIn('е\u0301', original)

    def test_multilingual_control_restricts_nonlatin_words_to_two_byte_letters(self):
        self.assertEqual(pure_words('λέξη ἄλφα abc слово', 'el', two_byte_letters=True)[1], ['λέξη'])
        self.assertEqual(pure_words('שלום abc мир', 'he', two_byte_letters=True)[1], ['שלום'])

    def test_reordered_head_can_have_perfect_set_overlap(self):
        first = {'merges': [('a', 'b'), ('c', 'd'), ('ab', 'e')],
                 'learned': ['ab', 'cd', 'abe']}
        second = {'merges': [('c', 'd'), ('a', 'b'), ('ab', 'e')],
                  'learned': ['cd', 'ab', 'abe']}
        result = compare_models(first, second, [1, 2, 3])
        self.assertEqual(result['exact_merge_prefix'], 0)
        self.assertEqual(result['curve'][1]['token_overlap'], 1)
        self.assertEqual(result['curve'][1]['same_rank_merge_fraction'], 0)
        self.assertEqual(result['curve'][2]['same_rank_merge_fraction'], 1/3)

    def test_same_token_with_different_merge_is_not_same_order(self):
        first = {'merges': [('a', 'bc')], 'learned': ['abc']}
        second = {'merges': [('ab', 'c')], 'learned': ['abc']}
        result = compare_models(first, second, [1])
        self.assertEqual(result['curve'][0]['token_overlap'], 1)
        self.assertEqual(result['exact_merge_prefix'], 0)

    def test_identical_models_and_missing_head_sizes(self):
        model = {'merges': [('a', 'b'), ('ab', 'c')], 'learned': ['ab', 'abc']}
        result = compare_models(model, model, [1, 2, 3])
        self.assertEqual(result['exact_merge_prefix'], 2)
        self.assertEqual(result['full_learned_token_overlap'], 1)
        self.assertEqual([p['k'] for p in result['curve']], [1, 2])

    def test_survival_distinguishes_rank_changes_from_missing_tokens(self):
        first = {'merges': [('a', 'b'), ('c', 'd'), ('e', 'f')],
                 'learned': ['ab', 'cd', 'ef']}
        second = {'merges': [('g', 'h'), ('e', 'f'), ('a', 'b')],
                  'learned': ['gh', 'ef', 'ab']}
        result = compare_models(first, second, [1, 2, 3])
        self.assertEqual(result['curve'][0]['token_overlap'], 0)
        self.assertEqual(result['curve'][0]['head_in_other_full_vocab'], 0.5)
        self.assertEqual(result['curve'][1]['head_in_other_full_vocab'], 0.5)
        self.assertEqual(result['membership_prefix_a_in_b'], 1)
        self.assertEqual(result['membership_prefix_b_in_a'], 0)

    def test_oracle_bounds_use_exact_counts_without_weighting_twice(self):
        # A has 300 bytes and B 700; the exact counts already include alpha.
        record = lambda count, size: {'count': count, 'frequency': count / size}
        result = strict_bounds([record(21, 300)], [record(18, 300)],
                               [record(20, 700)], [record(19, 700)], 0.3)
        self.assertTrue(result['all_raw_inequalities_hold'])
        self.assertTrue(result['contains_known_alpha'])
        self.assertEqual(result['status'], 'feasible')
        self.assertNotIn('estimate', result)

    def test_oracle_projection_detects_same_set_in_different_order(self):
        first = [{'pair': ['a', 'b'], 'token': 'ab'}, {'pair': ['c', 'd'], 'token': 'cd'}]
        second = list(reversed(first))
        result = projection_comparison(first, second)
        self.assertEqual(result['expected_prefix_token_overlap'], 1)
        self.assertEqual(result['exact_pair_prefix'], 0)
        self.assertFalse(result['exact_projection_match'])


if __name__ == '__main__':
    unittest.main()
