"""Oracle joint/independent BPE comparison using identical empirical inputs.

This diagnostic intentionally reads joint metadata and merges. It is not a
vocabulary-only attack evaluation. It reuses exact-marginal models from the
head-stability study. The separate sampling-control mode evaluates slack-based
vocabulary-only inference with independently sampled reference corpora.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context

from tokenizers import Tokenizer

from infer_mixture import (BYTE_VALUES, classify_token, model_merges,
                           selected_frequencies, select_tail, estimate, save_json,
                           solve_constraints, estimate_multilingual, tokenizer_prefix)
from script_examples.check_head_stability import (marginal_meta, sample_fingerprint,
                                                 train as train_file_sample)


def display(token):
    return bytes(BYTE_VALUES[c] for c in token).decode('utf-8', errors='backslashreplace')


def script_merges(merges, language):
    records, seen = [], set()
    for rank, (left, right) in enumerate(merges):
        token = left + right
        if classify_token(token) == language and token not in seen:
            records.append({'rank': rank, 'pair': [left, right], 'token': token,
                            'display': display(token)})
            seen.add(token)
    return records


def projection_comparison(joint, mono):
    size = len(joint)
    def prefix(key):
        result = 0
        for a, b in zip(joint, mono):
            if a[key] != b[key]:
                break
            result += 1
        return result
    pair_prefix, token_prefix = prefix('pair'), prefix('token')
    joint_set = {r['token'] for r in joint}
    prefix_set = {r['token'] for r in mono[:size]}
    missing = [{'script_ordinal': i + 1, **record} for i, record in enumerate(mono[:size])
               if record['token'] not in joint_set]
    return {'joint_script_merges': size, 'mono_script_merges': len(mono),
            'exact_pair_prefix': pair_prefix, 'exact_token_prefix': token_prefix,
            'exact_projection_match': pair_prefix == size and len(mono) >= size,
            'expected_prefix_token_overlap': len(joint_set & prefix_set) / size if size else None,
            'joint_tokens_absent_from_entire_mono': len(joint_set - {r['token'] for r in mono}),
            'mono_prefix_tokens_absent_from_joint': len(prefix_set - joint_set),
            'first_missing_script_ordinal': missing[0]['script_ordinal'] if missing else None,
            'first_missing_examples': missing[:5],
            'first_pair_mismatch': ({'script_ordinal': pair_prefix + 1,
                                     'joint': joint[pair_prefix], 'mono': mono[pair_prefix]}
                                    if pair_prefix < min(size, len(mono)) else None)}


def strict_bounds(a_in, a_out, b_in, b_out, known_alpha):
    lower = [b['frequency'] / (a['frequency'] + b['frequency'])
             for a in a_in for b in b_out if a['frequency'] + b['frequency'] > 0]
    upper = [b['frequency'] / (a['frequency'] + b['frequency'])
             for a in a_out for b in b_in if a['frequency'] + b['frequency'] > 0]
    lower_violations = [(a, b) for a in a_in for b in b_out if a['count'] < b['count']]
    upper_violations = [(a, b) for a in a_out for b in b_in if b['count'] < a['count']]
    lo, hi = max(lower, default=0), min(upper, default=1)
    informative = bool(lower and upper)
    return {'lower': lo, 'upper': hi,
            'status': ('insufficient_evidence' if not informative else
                       'conflicting' if lo > hi + 1e-12 else 'feasible'),
            'contains_known_alpha': informative and lo - 1e-12 <= known_alpha <= hi + 1e-12,
            'raw_lower_violations': len(lower_violations),
            'raw_upper_violations': len(upper_violations),
            'raw_comparisons': len(a_in) * len(b_out) + len(a_out) * len(b_in),
            'all_raw_inequalities_hold': not lower_violations and not upper_violations and informative}


def check_case(folders, corpus, epsilon, tail):
    joint_meta = json.loads((folders['joint'] / 'meta.json').read_text())
    joint_model = Tokenizer.from_file(str(folders['joint'] / 'tokenizer.json'))
    joint_cfg = json.loads(joint_model.to_str())
    joint_merges = model_merges(joint_model)
    joint_vocab = set(joint_model.get_vocab()) - {'[UNK]'}
    assignments = Counter(classify_token(t) for t in joint_vocab)
    byte_counts = joint_meta['byte_count']
    known_alpha = byte_counts['en'] / sum(byte_counts.values())
    plans, result = {}, {'known_alpha': known_alpha, 'byte_count': byte_counts, 'languages': {}}
    for language, label in [('en', 'A'), ('ru', 'B')]:
        meta = json.loads((folders[language] / 'meta.json').read_text())
        expected = marginal_meta(joint_meta, language, corpus)
        assert meta['train_files'] == expected['train_files']
        assert meta['byte_count'] == expected['byte_count']
        assert sample_fingerprint(meta) == sample_fingerprint(expected)
        model = Tokenizer.from_file(str(folders[language] / 'tokenizer.json'))
        cfg = json.loads(model.to_str())
        assert cfg['pre_tokenizer'] == joint_cfg['pre_tokenizer']
        assert cfg['normalizer'] == joint_cfg['normalizer']
        assert meta['tokenizers_version'] == joint_meta['tokenizers_version']
        merges = model_merges(model)
        j_records = script_merges(joint_merges, label)
        m_records = script_merges(merges, label)
        comparison = projection_comparison(j_records, m_records)
        boundary = len(j_records)
        assert 0 < boundary < len(m_records), 'Need an included and a next monolingual merge'
        cut_in, cut_out = m_records[boundary - 1], m_records[boundary]
        included, excluded, diagnostic = select_tail(
            merges, model.get_vocab(), joint_vocab, label, assignments[label], epsilon, tail,
            'LATIN', 'CYRILLIC')
        files = [Path(path) for path, count in meta['train_files'].items() for _ in range(count)]
        assert sum(p.stat().st_size for p in files) == byte_counts[language]
        records = {r['rank']: r for r in included + excluded + [cut_in, cut_out]}
        plans[language] = {'model': model, 'merges': merges, 'files': files,
                           'records': list(records.values()), 'included': included, 'excluded': excluded,
                           'cut_in': cut_in, 'cut_out': cut_out, 'joint_records': j_records}
        result['languages'][language] = {'model': str(folders[language]),
            'exact_input_verified': True, 'input_sha256': sample_fingerprint(meta),
            'projection': comparison, 'membership_diagnostics': diagnostic}
    # Candidate selection and structural comparisons are complete before counting.
    frequencies = {}
    for language, plan in plans.items():
        measured = selected_frequencies(plan['model'], plan['files'], plan['merges'],
                                        plan['records'], byte_counts[language])
        by_rank = {r['rank']: r for r in measured}
        included = [by_rank[r['rank']] for r in plan['included']]
        excluded = [by_rank[r['rank']] for r in plan['excluded']]
        cut_in, cut_out = by_rank[plan['cut_in']['rank']], by_rank[plan['cut_out']['rank']]
        frequencies[language] = {'in': included, 'out': excluded, 'cut_in': cut_in, 'cut_out': cut_out}
        result['languages'][language].update({
            'membership_candidates': {'included': included, 'excluded': excluded},
            'rank_implied_cut': {'in': cut_in, 'out': cut_out,
                                'in_is_joint_member': cut_in['token'] in joint_vocab,
                                'out_is_not_joint_member': cut_out['token'] not in joint_vocab}})
    a, b = frequencies['en'], frequencies['ru']
    result['rank_implied_boundary'] = strict_bounds(
        [a['cut_in']], [a['cut_out']], [b['cut_in']], [b['cut_out']], known_alpha)
    result['membership_tail_boundary'] = strict_bounds(a['in'], a['out'], b['in'], b['out'], known_alpha)
    # Oracle-only traces: quantify both corpora's contributions to a joint merge.
    events = {}
    for language, plan in plans.items():
        mismatch = result['languages'][language]['projection']['first_pair_mismatch']
        for name, record in [('last_' + language, plan['joint_records'][-1]),
                             ('first_mismatch_' + language, mismatch['joint'] if mismatch else None)]:
            if record:
                events.setdefault(record['rank'], dict(record, reasons=[]))['reasons'].append(name)
    for rank, (left, right) in enumerate(joint_merges):
        if classify_token(left + right) == 'shared':
            events.setdefault(rank, {'rank': rank, 'pair': [left, right], 'token': left + right,
                                    'display': display(left + right), 'reasons': []})['reasons'].append('shared_example')
            break
    events = list(events.values())
    traces = {}
    for language, plan in plans.items():
        traces[language] = {r['rank']: r for r in selected_frequencies(
            joint_model, plan['files'], joint_merges, events, byte_counts[language])}
    combined = selected_frequencies(joint_model, plans['en']['files'] + plans['ru']['files'],
                                    joint_merges, events, sum(byte_counts.values()))
    result['joint_event_traces'] = []
    for event in combined:
        en, ru = traces['en'][event['rank']]['count'], traces['ru'][event['rank']]['count']
        assert en + ru == event['count']
        result['joint_event_traces'].append(dict(event, count_en=en, count_ru=ru,
                                                both_corpora_contribute=en > 0 and ru > 0))
    # At each first mismatch, compare the alternative mono pair in the SAME
    # joint-prefix state. This distinguishes sample mismatch from joint coupling.
    for language in ['en', 'ru']:
        mismatch = result['languages'][language]['projection']['first_pair_mismatch']
        if not mismatch:
            continue
        rank = mismatch['joint']['rank']
        alternative = mismatch['mono']
        overridden = joint_merges[:rank] + [tuple(alternative['pair'])]
        candidate = dict(alternative, rank=rank)
        contributions = {}
        for source_language, plan in plans.items():
            row = selected_frequencies(joint_model, plan['files'], overridden, [candidate],
                                        byte_counts[source_language])[0]
            contributions[source_language] = row['count']
        actual = next(r for r in result['joint_event_traces'] if r['rank'] == rank)
        mismatch['alternative_counts_at_same_joint_state'] = contributions
        mismatch['joint_choice_counts'] = {'en': actual['count_en'], 'ru': actual['count_ru']}
        mismatch['joint_choice_at_least_as_frequent'] = actual['count'] >= sum(contributions.values())
        assert mismatch['joint_choice_at_least_as_frequent']
    return result


def pure_words(text, language, *, two_byte_letters=False):
    words = ''.join(c if unicodedata.category(c)[0] in {'L', 'M'} else ' ' for c in text).split()
    script = {'en': 'LATIN', 'ru': 'CYRILLIC', 'el': 'GREEK', 'he': 'HEBREW'}[language]
    filtered = [word for word in words if (
        re.fullmatch('[A-Za-z]+', word) is not None if language == 'en' else
        all(unicodedata.name(c, '').startswith(script + ' ') and unicodedata.category(c).startswith('L')
            and (not two_byte_letters or len(c.encode('utf-8')) == 2)
            for c in word))]
    return words, filtered


def disjoint_control(source_joint, output, epsilon=1024, tail=32):
    """Transform exact source samples into disjoint byte-alphabet word streams.

    This intentionally changes preprocessing for a separate mechanism control.
    It is not the unfiltered paper-style OPUS experiment.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_meta = json.loads((Path(source_joint) / 'meta.json').read_text())
    # Resolve language ownership using metadata/known source-file layout, not
    # character classification. This also works for the study's reused model.
    pure_files, statistics = {}, {}
    for lang in ['en', 'ru']:
        inputs = {}
        for filename, count in source_meta['train_files'].items():
            path = Path(filename)
            if path.parent.name == lang or (path.parent.name == '.training_inputs' and path.name.startswith(lang + '_')):
                inputs[filename] = count
        assert sum(Path(f).stat().st_size * n for f, n in inputs.items()) == source_meta['byte_count'][lang]
        kept, source_words = [], 0
        for filename, count in inputs.items():
            text = Path(filename).read_text(encoding='utf-8')
            words, filtered = pure_words(text, lang)
            source_words += len(words) * count
            kept.extend(filtered * count)
        path = output / 'corpus' / lang / 'sample.txt'
        path.parent.mkdir(parents=True)
        path.write_text('\n'.join(kept) + '\n', encoding='utf-8')
        pure_files[lang] = path
        statistics[lang] = {'source_words': source_words, 'retained_words': len(kept),
                            'bytes': path.stat().st_size,
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    alphabets = {lang: set(path.read_bytes()) - {10} for lang, path in pure_files.items()}
    assert not alphabets['en'] & alphabets['ru']
    joint = output / 'models' / 'joint'
    joint.mkdir(parents=True)
    meta = {'train_files': {str(path): 1 for path in pure_files.values()},
            'byte_count': {lang: path.stat().st_size for lang, path in pure_files.items()},
            'total_bytes': sum(path.stat().st_size for path in pure_files.values()),
            'seed': 0, 'sampling': 'all script-pure transformed exact source records'}
    (joint / 'meta.json').write_text(json.dumps(meta))
    folders = {'joint': joint}
    with (output / 'training.log').open('w') as log:
        def train(folder, initial):
            if not folder.exists():
                folder.mkdir(parents=True)
                (folder / 'meta.json').write_text(json.dumps(initial))
            subprocess.run([sys.executable, 'train_mixed_tokenizer.py', '--output_dir', str(folder),
                            '--corpus_dir', str(output / 'corpus'), '--total_bytes', str(initial['total_bytes']),
                            '--vocab_size', '8000', '--seed', '0'], check=True, stdout=log, stderr=subprocess.STDOUT)
        train(joint, meta)
        trained_joint = json.loads((joint / 'meta.json').read_text())
        for lang in ['en', 'ru']:
            folder = output / 'models' / lang
            train(folder, marginal_meta(trained_joint, lang, output / 'corpus'))
            folders[lang] = folder
    result = check_case(folders, output / 'corpus', epsilon, tail)
    all_joint = model_merges(Tokenizer.from_file(str(joint / 'tokenizer.json')))
    full_projections = {}
    for lang in ['en', 'ru']:
        projected = [pair for pair in all_joint
                     if set(BYTE_VALUES[c] for c in ''.join(pair)) <= alphabets[lang]]
        independent = model_merges(Tokenizer.from_file(str(folders[lang] / 'tokenizer.json')))
        full_projections[lang] = {'joint_merges': len(projected),
                                 'exact_prefix_match': projected == independent[:len(projected)]}
    assert sum(r['joint_merges'] for r in full_projections.values()) == len(all_joint)
    result.update({'control': 'script-pure, disjoint letter bytes; one word per line',
                   'source_joint': str(source_joint), 'preprocessing_statistics': statistics,
                   'letter_byte_alphabets_disjoint': True,
                   'full_byte_owned_projections': full_projections,
                   'note': 'Shared newline is an isolated one-symbol pretoken; no mergeable whitespace pairs. Alpha changes after filtering and is recorded, not forced to 0.5.'})
    (output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def sampling_control(source_control, source_corpus, output, seeds=3, epsilon=1024, tail=32):
    """Keep disjoint preprocessing and change only access to training samples.

    Joint/reference models sample the same fixed pool using the original byte
    file sampler with different seeds. No held-out split or extra data is used.
    Predictions (including both objectives) are saved before scoring metadata.
    """
    output, source_corpus = Path(output).resolve(), Path(source_corpus).resolve()
    source_control = Path(source_control).resolve()
    output.mkdir(parents=True, exist_ok=False)
    corpus = output / 'corpus'
    source_records, alphabets = [], {}
    for lang in ['en', 'ru']:
        alphabets[lang] = set()
        for path in sorted((source_corpus / lang).glob('*.txt')):
            _, words = pure_words(path.read_text(encoding='utf-8'), lang)
            if not words:
                continue
            dest = corpus / lang / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = ('\n'.join(words) + '\n').encode('utf-8')
            dest.write_bytes(data)
            alphabets[lang].update(set(data) - {10})
            source_records.append({'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                   'purified': str(dest), 'bytes': len(data), 'words': len(words),
                                   'sha256': hashlib.sha256(data).hexdigest(), 'language': lang})
    assert alphabets['en'] and alphabets['ru'] and not alphabets['en'] & alphabets['ru']
    save_json(output / 'manifest.json', {'source': str(source_corpus), 'files': source_records,
        'preprocessing': 'same pure_words filter as exact control; one retained word per line',
        'letter_byte_alphabets_disjoint': True, 'tokenizer_vocabulary_limit': 8000,
        'joint_bytes': 1000000, 'reference_bytes_per_language': 500000,
        'sampling': 'shuffled files, repeated if needed, final byte prefix; independent seeds',
        'joint_seeds': [0], 'reference_seeds': list(range(seeds)), 'epsilon': epsilon, 'tail': tail,
        'source_control': str(source_control),
        'code_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [Path(__file__), Path('infer_mixture.py'), Path('train_mixed_tokenizer.py')]}})

    def predict(vocab, reference, destination):
        prediction = estimate(vocab, reference / 'en', reference / 'ru',
                              cache=output / '.mono_cache', epsilon=epsilon, tail=tail,
                              objective='linear_slack')
        frequencies = {}
        for label, profile in prediction['languages'].items():
            for side, included in [('in', True), ('out', False)]:
                frequencies[label + '_' + side] = [r['frequency'] for r in profile['candidates']
                                                   if r['included'] == included]
        prediction['solutions'] = {'linear_slack': prediction['solution'],
            'squared_hinge': solve_constraints(frequencies['A_in'], frequencies['A_out'],
                                               frequencies['B_in'], frequencies['B_out'])}
        save_json(destination, prediction)
        # Ground truth is deliberately unavailable to candidate selection/fitting.
        truth = json.loads((vocab.parent / 'meta.json').read_text())
        alpha = truth['byte_count']['en'] / sum(truth['byte_count'].values())
        solution = prediction['solution']
        informative = solution['status'] != 'insufficient_evidence'
        lower, upper = solution.get('lower_thresholds', []), solution.get('upper_thresholds', [])
        row = {'prediction': str(destination), 'joint': str(vocab.parent), 'alpha_actual': alpha,
               'reference': str(reference), 'status': solution['status'],
               'strict_lower': solution['strict_lower'], 'strict_upper': solution['strict_upper'],
               'strict_covers_truth': (solution['strict_lower'] - 1e-12 <= alpha <= solution['strict_upper'] + 1e-12
                                       if informative else None),
               'violations_at_truth': (sum(x > alpha + 1e-12 for x in lower)
                                       + sum(x < alpha - 1e-12 for x in upper)),
               'constraints': len(lower) + len(upper),
               'solutions': {name: {'estimate': s['estimate'],
                   'absolute_error': abs(s['estimate'] - alpha) if s['estimate'] is not None else None,
                   'total_linear_slack': s.get('total_linear_slack'),
                   'optimal_alpha_lower': s.get('optimal_alpha_lower'),
                   'optimal_alpha_upper': s.get('optimal_alpha_upper')}
                   for name, s in prediction['solutions'].items()}}
        return row, truth

    # Recheck the prior oracle with the actual vocabulary-only estimator.
    baseline, _ = predict(source_control / 'models/joint/vocab_only.json', source_control / 'corpus',
                          output / 'exact_sample_prediction.json')
    print(json.dumps({'exact_sample': baseline}), flush=True)
    references, joints = [], []
    with (output / 'training.log').open('w') as log:
        for seed in range(seeds):
            reference = output / 'references' / f'seed_{seed}'
            models = {}
            for index, lang in enumerate(['en', 'ru']):
                folder = output / 'reference_models' / f'seed_{seed}' / lang
                train_file_sample(corpus, folder, [lang], 500000, 10000 + 2*seed + index, 8000, log)
                meta = json.loads((folder / 'meta.json').read_text())
                models[lang] = meta
                dest = reference / lang / 'sample.txt'
                dest.parent.mkdir(parents=True)
                # Full shards end in newline; only the last selected shard can
                # be truncated. Concatenation therefore preserves pretoken counts.
                with dest.open('wb') as stream:
                    for filename, count in meta['train_files'].items():
                        for _ in range(count):
                            stream.write(Path(filename).read_bytes())
                assert dest.stat().st_size == meta['byte_count'][lang]
            references.append((seed, reference, models))
        for alpha in [.1, .3, .5, .7, .9]:
            folder = output / 'runs' / f'alpha_{round(100*alpha):03d}' / 'seed_0'
            train_file_sample(corpus, folder, ['en', 'ru'], 1000000, 0, 8000, log, alpha=alpha)
            joints.append(folder)
    rows = []
    for joint in joints:
        for seed, reference, ref_models in references:
            destination = output / 'predictions' / joint.parent.name / f'reference_{seed}.json'
            row, truth = predict(joint / 'vocab_only.json', reference, destination)
            row['reference_seed'] = seed
            row['exact_sample_fingerprints_differ'] = {
                lang: sample_fingerprint(marginal_meta(truth, lang, corpus)) != sample_fingerprint(ref_models[lang])
                for lang in ['en', 'ru']}
            assert all(row['exact_sample_fingerprints_differ'].values())
            rows.append(row)
            save_json(destination.with_name(destination.stem + '_score.json'), row)
            print(json.dumps(row), flush=True)
    metrics = {}
    for name in ['linear_slack', 'squared_hinge']:
        errors = [r['solutions'][name]['absolute_error'] for r in rows
                  if r['solutions'][name]['absolute_error'] is not None]
        metrics[name] = {'scored_trials': len(errors),
                         'mean_absolute_error': sum(errors) / len(errors) if errors else None,
                         'root_mean_squared_error': math.sqrt(sum(e*e for e in errors) / len(errors)) if errors else None,
                         'max_absolute_error': max(errors, default=None)}
    summary = {'experiment': 'disjoint-script same-pool independent file sampling',
               'vocab_limit': 8000, 'epsilon': epsilon, 'tail': tail,
               'exact_sample_control': baseline, 'trials': rows, 'metrics': metrics,
               'strict_coverage_count': sum(r['strict_covers_truth'] is True for r in rows),
               'status_counts': dict(Counter(r['status'] for r in rows)),
               'note': 'Five fixed joint tokenizers, each evaluated with multiple reference draws. Trials share data and are correlated; this small pool is repeated to meet byte budgets. The minimizing-alpha range is an optimization result, not a confidence interval.'}
    save_json(output / 'summary.json', summary)
    return summary


def record_key(words):
    """Deduplicate and partition whole cleaned records, retaining word counts."""
    return hashlib.blake2b(('\n'.join(words) + '\n').encode('utf-8'), digest_size=16).digest()


def prepare_opus_training(raw, output):
    """Stream full OPUS train files into four record-disjoint clean pools."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    raw, output = Path(raw).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    specifications = [
        ('en-ru', ['en', 'ru'], '9b0b9580abef16fa28d74d2eeae359844e5ad372ebbfb6f8c8560add85aa69de'),
        ('el-en', ['el'], 'f2ff1e42812a294436d82431b0565750c950f17dd46e7bd384fc25744147160b'),
        ('en-he', ['he'], '28994d37e69796aaddaed9d71060a448592d8c8eb9906f7f39cd1661ab1afa4a')]
    languages = ['en', 'ru', 'el', 'he']
    partitions = ['joint', 'references/seed_0', 'references/seed_1', 'references/seed_2']
    statistics = {lang: dict(source_records=0, empty_records=0, duplicate_clean_records=0,
                             unique_clean_records=0, retained_words=0) for lang in languages}
    seen = {lang: set() for lang in languages}
    markers, pairs = {lang: set() for lang in languages}, {lang: set() for lang in languages}
    known_words = {lang: set() for lang in languages}
    buffers, buffer_bytes, files = {}, {}, []
    identities = {}
    for lang in languages:
        for partition in partitions:
            key = (lang, partition)
            buffers[key], buffer_bytes[key] = [], 0
            ids = output / 'record_ids' / partition / (lang + '.txt')
            ids.parent.mkdir(parents=True, exist_ok=True)
            identities[key] = ids.open('w')

    def flush(lang, partition):
        key = (lang, partition)
        if not buffers[key]:
            return
        index = sum(f['language'] == lang and f['partition'] == partition for f in files)
        path = output / partition / lang / f'{index:05d}.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        data = b''.join(buffers[key])
        path.write_bytes(data)
        files.append({'language': lang, 'partition': partition, 'path': str(path),
                      'bytes': len(data), 'records': len(buffers[key]),
                      'sha256': hashlib.sha256(data).hexdigest()})
        buffers[key], buffer_bytes[key] = [], 0

    sources = []
    try:
        for pair, columns, expected in specifications:
            path = raw / (pair + '_train.parquet')
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected:
                raise ValueError('Training Parquet checksum mismatch: ' + str(path))
            parquet = pq.ParquetFile(path)
            sources.append({'pair': pair, 'languages': columns, 'path': str(path),
                            'bytes': path.stat().st_size, 'sha256': digest,
                            'records': parquet.metadata.num_rows})
            for batch in parquet.iter_batches(batch_size=8192, columns=['translation'], use_threads=False):
                for translation in batch.column(0).to_pylist():
                    for lang in columns:
                        stats = statistics[lang]
                        stats['source_records'] += 1
                        _, words = pure_words(translation[lang], lang, two_byte_letters=True)
                        if not words:
                            stats['empty_records'] += 1
                            continue
                        digest = record_key(words)
                        if digest in seen[lang]:
                            stats['duplicate_clean_records'] += 1
                            continue
                        seen[lang].add(digest)
                        partition = partitions[digest[0] >> 6]
                        data = ('\n'.join(words) + '\n').encode('utf-8')
                        key = (lang, partition)
                        buffers[key].append(data)
                        buffer_bytes[key] += len(data)
                        identities[key].write(digest.hex() + '\n')
                        stats['unique_clean_records'] += 1
                        stats['retained_words'] += len(words)
                        for word in words:
                            if word not in known_words[lang]:
                                known_words[lang].add(word)
                                encoded = word.encode('utf-8')
                                markers[lang].update(b for b in encoded if b < 128 or b >= 192)
                                pairs[lang].update(zip(encoded, encoded[1:]))
                        if buffer_bytes[key] >= 512000:
                            flush(lang, partition)
                print(json.dumps({'source': pair, 'processed_records': statistics[columns[0]]['source_records']}), flush=True)
    finally:
        for stream in identities.values():
            stream.close()
    for lang in languages:
        for partition in partitions:
            flush(lang, partition)
    for i, lang in enumerate(languages):
        for other in languages[i+1:]:
            assert not markers[lang] & markers[other]
            assert not pairs[lang] & pairs[other]
    budgets = {partition: {lang: sum(f['bytes'] for f in files
                    if f['partition'] == partition and f['language'] == lang)
                for lang in languages} for partition in partitions}
    manifest = {'dataset': 'Helsinki-NLP/opus-100', 'revision': '805090dc28bf78897da9641cdf08b61287580df9',
        'split': 'train', 'sources': sources, 'statistics': statistics, 'files': files,
        'partition_bytes': budgets, 'record_disjoint': True, 'record_deduplication': True,
        'partition_rule': 'BLAKE2b-128 of cleaned whole-record word stream; top two digest bits select joint/ref0/ref1/ref2',
        'preprocessing': 'same two-byte-letter disjoint control; whole cleaned records deduplicated globally per language; words retain natural multiplicity',
        'byte_ownership_markers': {lang: sorted(v) for lang, v in markers.items()},
        'initial_byte_pairs': {lang: sorted(v) for lang, v in pairs.items()},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(output / 'manifest.json', manifest)
    print(json.dumps({'partition_bytes': budgets, 'statistics': statistics}), flush=True)
    return manifest


def write_tokenizer_prefix(source, output, vocab_size):
    """Export a smaller joint tokenizer on the exact same empirical sample."""
    source, output = Path(source), Path(output)
    tokenizer = tokenizer_prefix(Tokenizer.from_file(str(source/'tokenizer.json')), vocab_size)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output/'tokenizer.json'))
    save_json(output/'vocab.json', tokenizer.get_vocab())
    save_json(output/'vocab_only.json', sorted(set(tokenizer.get_vocab())-{'[UNK]'}))
    (output/'merges.txt').write_text('#version: 0.2\n'+''.join(a+' '+b+'\n' for a,b in model_merges(tokenizer)))
    meta = json.loads((source/'meta.json').read_text())
    meta.update({'vocab_size_requested': vocab_size, 'vocab_size_actual': tokenizer.get_vocab_size(),
                 'derived_from_model': str(source.resolve()), 'derivation': 'exact BPE trajectory prefix'})
    save_json(output/'meta.json', meta)


def multilingual_control(source, output, seeds=3, epsilon=1024, tail=32, *, resume=False,
                         prepared=False, joint_bytes=1000000, reference_bytes=500000, workers=1,
                         vocab_size=8000, joint_seed=0, mixtures=None, reference_ids=None,
                         reference_run=None, joint_run=None, exact_run=None, auxiliary_vocab_size=None):
    """Four-language extension of the disjoint, independently sampled control."""
    scripts = {'en': 'LATIN', 'ru': 'CYRILLIC', 'el': 'GREEK', 'he': 'HEBREW'}
    languages = list(scripts)
    reference_ids = list(range(seeds)) if reference_ids is None else list(reference_ids)
    if len(reference_ids) != seeds or len(set(reference_ids)) != seeds:
        raise ValueError('Reference IDs must specify one distinct pool for each draw')
    if mixtures is None:
        mixtures = [('uniform', [.25]*4)]
        mixtures += [(lang+'_heavy', [.55 if i == j else .15 for i in range(4)])
                     for j, lang in enumerate(languages)]
    auxiliary_vocab_size = vocab_size if auxiliary_vocab_size is None else auxiliary_vocab_size
    source, output = Path(source).resolve(), Path(output).resolve()
    ref_root = Path(reference_run).resolve() if reference_run else output
    exact_root = Path(exact_run).resolve() if exact_run else output
    cache = ref_root/'.mono_cache' if reference_run else output/'.mono_cache'
    seed_folder = f'seed_{joint_seed}'
    allocation = os.environ.get('SLURM_CPUS_PER_TASK') or os.environ.get('SLURM_CPUS_ON_NODE')
    if workers < 1 or (allocation and workers > int(allocation)):
        raise ValueError('Worker count exceeds the Slurm CPU allocation')
    output.mkdir(parents=True, exist_ok=resume)
    if resume and (output / 'summary.json').exists():
        raise ValueError('This experiment is already complete')
    corpus = source / 'joint' if prepared else output / 'corpus'
    records, markers, initial_pairs = [], {}, {}
    prepared_manifest = None
    if prepared:
        prepared_manifest = json.loads((source / 'manifest.json').read_text())
        assert prepared_manifest['record_disjoint'] and prepared_manifest['record_deduplication']
        assert 1 <= seeds <= 3
        assert all(0 <= i < 3 for i in reference_ids)
        records = prepared_manifest['files']
        for item in records:
            with Path(item['path']).open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256']
        markers = {lang: set(prepared_manifest['byte_ownership_markers'][lang]) for lang in languages}
        initial_pairs = {lang: set(map(tuple, prepared_manifest['initial_byte_pairs'][lang])) for lang in languages}
    for lang in ([] if prepared else languages):
        markers[lang], initial_pairs[lang] = set(), set()
        for path in sorted((source / lang).glob('*.txt')):
            original, words = pure_words(path.read_text(encoding='utf-8'), lang, two_byte_letters=True)
            if not words:
                continue
            dest = corpus / lang / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = ('\n'.join(words) + '\n').encode('utf-8')
            if dest.exists():
                assert resume and dest.read_bytes() == data, 'Purified corpus changed'
            else:
                dest.write_bytes(data)
            markers[lang].update(b for b in data if (b < 128 and b != 10) or b >= 192)
            for word in words:
                encoded = word.encode('utf-8')
                initial_pairs[lang].update(zip(encoded, encoded[1:]))
            records.append({'language': lang, 'source': str(path),
                'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'purified': str(dest), 'sha256': hashlib.sha256(data).hexdigest(),
                'bytes': len(data), 'source_words': len(original), 'retained_words': len(words)})
        assert markers[lang] and initial_pairs[lang], 'Missing usable source language: ' + lang
    for i, lang in enumerate(languages):
        for other in languages[i+1:]:
            assert not markers[lang] & markers[other], 'Language byte markers overlap'
            assert not initial_pairs[lang] & initial_pairs[other], 'Initial merge candidates overlap'
    manifest = {'source': str(source), 'scripts': scripts, 'files': records,
        'vocab_limit': vocab_size, 'joint_bytes': joint_bytes, 'reference_bytes_per_language': reference_bytes,
        'prepared_record_disjoint_pools': prepared, 'repetition_allowed': not prepared,
        'execution_workers': workers,
        'prepared_manifest_sha256': hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest() if prepared else None,
        'reference_draws': seeds, 'reference_ids': reference_ids, 'joint_seed': joint_seed,
        'mixtures': {label: dict(zip(languages, weights)) for label,weights in mixtures},
        'reference_run': str(ref_root) if reference_run else None,
        'joint_run': str(Path(joint_run).resolve()) if joint_run else None,
        'exact_run': str(exact_root) if exact_run else None,
        'auxiliary_vocab_size': auxiliary_vocab_size, 'epsilon': epsilon, 'tail': tail,
        'preprocessing': 'whole ASCII English words; other scripts restricted to two-byte Unicode letters; one word per line',
        'byte_ownership_markers': {lang: sorted(values) for lang, values in markers.items()},
        'initial_pair_sets_disjoint': True,
        'note': 'Continuation bytes may be shared. Distinct lead-byte sets and two-byte letters ensure each merge product has a unique language marker. Exact merge projections are checked below.',
        'analysis_code_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path('infer_mixture.py'), Path('train_mixed_tokenizer.py'),
             Path('script_examples/check_head_stability.py')]}}
    if resume:
        original = json.loads((output / 'manifest.json').read_text())
        execution_fields = {'analysis_code_sha256', 'execution_workers'}
        assert {k: v for k, v in original.items() if k not in execution_fields} == {
            k: v for k, v in manifest.items() if k not in execution_fields}, 'Resume configuration changed'
        save_json(output / 'resume_manifest.json', manifest)
    else:
        save_json(output / 'manifest.json', manifest)

    def train(*args, **kwargs):
        folder = args[1]
        if resume and (folder / 'tokenizer.json').exists():
            meta = json.loads((folder / 'meta.json').read_text())
            assert list(meta['byte_count']) == args[2]
            assert meta['total_bytes'] == args[3] and meta['seed'] == args[4]
            assert meta['vocab_size_requested'] == args[5]
            if kwargs.get('meta') is not None:
                assert meta['train_files'] == kwargs['meta']['train_files']
            if kwargs.get('weights') is not None:
                assert meta['requested_weights'] == dict(zip(args[2], kwargs['weights']))
            return
        if workers > 1:
            log_path = output / 'training_logs' / folder.relative_to(output).with_suffix('.log')
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('a') as stream:
                arguments = list(args)
                arguments[6] = stream
                train_file_sample(*arguments, **kwargs)
        else:
            train_file_sample(*args, **kwargs)

    def train_group(jobs):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(train, *arguments, **options) for arguments, options in jobs]
            for future in futures:
                future.result()

    def materialize(meta, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if resume and dest.exists():
            expected = b''.join(Path(filename).read_bytes() * count for filename, count in meta['train_files'].items())
            assert dest.read_bytes() == expected, 'Saved reference sample changed'
            return
        with dest.open('wb') as stream:
            for filename, count in meta['train_files'].items():
                for _ in range(count):
                    stream.write(Path(filename).read_bytes())
        assert dest.stat().st_size == sum(meta['byte_count'].values())

    references, joints = [], []
    with (output / 'training.log').open('a' if resume else 'w') as log:
        jobs = []
        for seed in reference_ids if not reference_run else []:
            ref_corpus = source / 'references' / f'seed_{seed}' if prepared else corpus
            for i, lang in enumerate(languages):
                folder = output / 'reference_models' / f'seed_{seed}' / lang
                jobs.append(((ref_corpus, folder, [lang], reference_bytes, 20000 + 4*seed + i, auxiliary_vocab_size, log),
                             {'no_repeat': prepared}))
        train_group(jobs)
        for seed in reference_ids:
            reference = ref_root / 'references' / f'seed_{seed}'
            ref_models = {}
            for i, lang in enumerate(languages):
                folder = ref_root / 'reference_models' / f'seed_{seed}' / lang
                meta = json.loads((folder / 'meta.json').read_text())
                if not reference_run:
                    materialize(meta, reference / lang / 'sample.txt')
                else:
                    assert (reference/lang/'sample.txt').stat().st_size == meta['byte_count'][lang]
                ref_models[lang] = meta
            references.append((seed, reference, ref_models))
        if joint_run:
            for label,_ in mixtures:
                folder = output/'runs'/label/seed_folder
                if not (resume and (folder/'tokenizer.json').exists()):
                    write_tokenizer_prefix(Path(joint_run)/'runs'/label/seed_folder, folder, vocab_size)
        else:
            train_group([((corpus, output/'runs'/label/seed_folder, languages, joint_bytes, joint_seed, vocab_size, log),
                           {'weights': weights, 'no_repeat': prepared}) for label, weights in mixtures])
        for label, weights in mixtures:
            folder = output / 'runs' / label / seed_folder
            meta = json.loads((folder / 'meta.json').read_text())
            assert meta['vocab_size_actual'] == vocab_size
            assert meta['seed'] == joint_seed
            assert meta['requested_weights'] == dict(zip(languages,weights))
            joints.append((label, folder))
        uniform = joints[0][1]
        uniform_meta = json.loads((uniform / 'meta.json').read_text())
        joint_merges = model_merges(Tokenizer.from_file(str(uniform / 'tokenizer.json')))
        projections = {lang: [] for lang in languages}
        for pair in joint_merges:
            values = {BYTE_VALUES[c] for c in ''.join(pair)}
            owners = [lang for lang in languages if values & markers[lang]]
            assert len(owners) == 1, 'Shared or unassigned merge product'
            projections[owners[0]].append(pair)
        projection_results = {}
        exact_reference = exact_root / 'exact_reference'
        if not exact_run:
            train_group([((corpus, exact_root/'exact_models'/lang, [lang], uniform_meta['byte_count'][lang], joint_seed, auxiliary_vocab_size, log),
                          {'meta': marginal_meta(uniform_meta, lang, corpus), 'no_repeat': prepared}) for lang in languages])
        for lang in languages:
            meta = marginal_meta(uniform_meta, lang, corpus)
            folder = exact_root / 'exact_models' / lang
            if not exact_run:
                materialize(meta, exact_reference / lang / 'sample.txt')
            else:
                assert sample_fingerprint(json.loads((folder/'meta.json').read_text())) == sample_fingerprint(meta)
            independent = model_merges(Tokenizer.from_file(str(folder / 'tokenizer.json')))
            match = projections[lang] == independent[:len(projections[lang])]
            projection_results[lang] = {'joint_merges': len(projections[lang]), 'exact_prefix_match': match}
            assert match, 'Exact-sample merge interleaving failed for ' + lang
    if resume and (output / 'exact_projection_check.json').exists():
        assert json.loads((output / 'exact_projection_check.json').read_text()) == projection_results
    else:
        save_json(output / 'exact_projection_check.json', projection_results)
    print(json.dumps({'exact_projections': projection_results}), flush=True)

    def predict(vocab, reference, path, future=None, reference_models=None):
        if resume and path.exists():
            prediction = json.loads(path.read_text())
            assert prediction['epsilon'] == epsilon and prediction['tail'] == tail
            assert prediction['scripts'] == scripts
            assert prediction['vocab_sha256'] == hashlib.sha256(vocab.read_bytes()).hexdigest()
        else:
            prediction = (future.result() if future is not None else
                estimate_multilingual(vocab, {lang: reference / lang for lang in languages}, scripts,
                    cache=cache, epsilon=epsilon, tail=tail,
                    reference_models=reference_models))
            save_json(path, prediction)
        truth = json.loads((vocab.parent / 'meta.json').read_text())
        alpha = {lang: truth['byte_count'][lang] / sum(truth['byte_count'].values()) for lang in languages}
        violations, comparisons = 0, 0
        for i in languages:
            included = [r['frequency'] for r in prediction['languages'][i]['candidates'] if r['included']]
            for j in languages:
                if i == j:
                    continue
                excluded = [r['frequency'] for r in prediction['languages'][j]['candidates'] if not r['included']]
                for a in included:
                    for b in excluded:
                        if a+b > 0:
                            comparisons += 1
                            violations += alpha[j]*b - alpha[i]*a > 1e-12
        solutions = {}
        for name, solution in prediction['solutions'].items():
            estimated = solution['estimate']
            errors = {lang: abs(estimated[lang]-alpha[lang]) for lang in languages} if estimated is not None else None
            solutions[name] = {'estimate': estimated, 'absolute_errors': errors,
                'mean_absolute_error': sum(errors.values()) / len(languages) if errors else None,
                'total_variation_error': sum(errors.values()) / 2 if errors else None,
                'total_linear_slack': solution.get('total_linear_slack'),
                'optimal_alpha_ranges': solution.get('optimal_alpha_ranges')}
        row = {'joint': str(vocab.parent), 'prediction': str(path), 'reference': str(reference),
               'alpha_actual': alpha, 'status': prediction['solutions']['linear_slack']['status'],
               'constraints': comparisons, 'violations_at_truth': int(violations), 'solutions': solutions,
               'candidate_counts': {lang: {key: prediction['languages'][lang]['diagnostics'][key]
                   for key in ['included_candidates', 'excluded_candidates']} for lang in languages}}
        return row, truth

    exact, _ = predict(uniform / 'vocab_only.json', exact_reference, output / 'exact_prediction.json',
        reference_models={lang: exact_root/'exact_models'/lang/'tokenizer.json' for lang in languages})
    assert exact['status'] == 'feasible' and exact['violations_at_truth'] == 0
    for lang in languages:
        interval = exact['solutions']['linear_slack']['optimal_alpha_ranges'][lang]
        assert interval['lower']-1e-7 <= exact['alpha_actual'][lang] <= interval['upper']+1e-7
    print(json.dumps({'exact_sample': exact}), flush=True)
    trials = []
    context = (ProcessPoolExecutor(max_workers=min(workers, seeds), mp_context=get_context('spawn'))
               if workers > 1 else nullcontext(None))
    with context as pool:
        for label, joint in joints:
            futures = {}
            if pool is not None:
                for seed, reference, _ in references:
                    path = output / 'predictions' / label / f'reference_{seed}.json'
                    if not (resume and path.exists()):
                        futures[seed] = pool.submit(estimate_multilingual, joint/'vocab_only.json',
                            {lang: reference/lang for lang in languages}, scripts,
                            cache=cache, epsilon=epsilon, tail=tail,
                            reference_models={lang: ref_root/'reference_models'/f'seed_{seed}'/lang/'tokenizer.json'
                                              for lang in languages})
            for seed, reference, ref_models in references:
                path = output / 'predictions' / label / f'reference_{seed}.json'
                row, truth = predict(joint / 'vocab_only.json', reference, path, future=futures.get(seed),
                    reference_models={lang: ref_root/'reference_models'/f'seed_{seed}'/lang/'tokenizer.json'
                                      for lang in languages})
                row.update({'mixture': label, 'reference_seed': seed,
                    'exact_sample_fingerprints_differ': {lang:
                        sample_fingerprint(marginal_meta(truth, lang, corpus)) != sample_fingerprint(ref_models[lang])
                        for lang in languages}})
                assert all(row['exact_sample_fingerprints_differ'].values())
                score_path = path.with_name(path.stem + '_score.json')
                if resume and score_path.exists():
                    assert json.loads(score_path.read_text()) == row
                else:
                    save_json(score_path, row)
                trials.append(row)
                print(json.dumps(row), flush=True)
    metrics = {}
    for name in ['linear_slack', 'squared_hinge']:
        scored = [r['solutions'][name] for r in trials if r['solutions'][name]['estimate'] is not None]
        errors = [e for row in scored for e in row['absolute_errors'].values()]
        metrics[name] = {'scored_trials': len(scored),
            'mean_absolute_error': sum(errors) / len(errors) if errors else None,
            'root_mean_squared_error': math.sqrt(sum(e*e for e in errors) / len(errors)) if errors else None,
            'mean_total_variation_error': sum(r['total_variation_error'] for r in scored) / len(scored) if scored else None,
            'per_language_mae': {lang: sum(r['absolute_errors'][lang] for r in scored)/len(scored) if scored else None
                                 for lang in languages}}
    summary = {'languages': languages, 'scripts': scripts, 'vocab_limit': vocab_size, 'epsilon': epsilon, 'tail': tail,
               'joint_seed': joint_seed, 'reference_ids': reference_ids,
               'exact_projection_check': projection_results, 'exact_sample_control': exact,
               'trials': trials, 'metrics': metrics,
               'status_counts': dict(Counter(r['status'] for r in trials)),
               'joint_bytes': joint_bytes, 'reference_bytes_per_language': reference_bytes,
               'prepared_record_disjoint_pools': prepared,
               'note': (f'{len(joints)} joint models and {len(references)} record-disjoint reference quartets; no artificial repetition. Joint models share a training pool. Optimal ranges are not confidence intervals.' if prepared else
                        'Five fixed joint models and independently sampled reference quartets from small repeated OPUS pools. Evaluations are correlated. Optimal coordinate ranges are not confidence intervals.')}
    save_json(output / 'summary.json', summary)
    return summary


def alpha_mixtures(alphas):
    if (not alphas or len(set(alphas)) != len(alphas)
            or any(not math.isfinite(a) or not 0 < a < 1 for a in alphas)):
        raise ValueError('Use distinct alpha values strictly between zero and one')
    # Put the uniform case first for the exact-sample control when available.
    ordered = sorted(alphas, key=lambda a: (abs(a-.25), a))
    return [('uniform' if a == .25 else 'alpha_' + str(a).replace('.', 'p'),
             [a]+[(1-a)/3]*3) for a in ordered]


def sweep_repeat(source, output, repeat, vocab_sizes, alphas, reference_run, epsilon, tail,
                 joint_bytes, reference_bytes, workers, resume):
    maximum = max(vocab_sizes)
    maximum_run = output/f'vocab_{maximum}'/f'repeat_{repeat}'
    results = []
    for size in sorted(vocab_sizes, reverse=True):
        folder = output/f'vocab_{size}'/f'repeat_{repeat}'
        if resume and (folder/'summary.json').exists():
            result = json.loads((folder/'summary.json').read_text())
            assert result['vocab_limit'] == size and result['joint_seed'] == repeat
        else:
            result = multilingual_control(source, folder, seeds=1, epsilon=epsilon, tail=tail,
                resume=resume and folder.exists(), prepared=True, joint_bytes=joint_bytes,
                reference_bytes=reference_bytes, workers=workers, vocab_size=size, joint_seed=repeat,
                mixtures=alpha_mixtures(alphas), reference_ids=[repeat], reference_run=reference_run,
                joint_run=maximum_run if size != maximum else None,
                exact_run=maximum_run if size != maximum else None,
                auxiliary_vocab_size=maximum+max(4000, 2*epsilon))
        results.append(result)
    return results


def vocabulary_sweep(source, output, previous, *, vocab_sizes, alphas, repeats=2,
                     joint_bytes=10000000, reference_bytes=5000000, epsilon=1024, tail=32,
                     workers=4, resume=False):
    """Paired repetitions and a vocabulary sweep over the existing clean pools."""
    import csv
    from shutil import copyfile
    source, output, previous = Path(source).resolve(), Path(output).resolve(), Path(previous).resolve()
    allocation = os.environ.get('SLURM_CPUS_PER_TASK') or os.environ.get('SLURM_CPUS_ON_NODE')
    if allocation and workers > int(allocation):
        raise ValueError('Worker count exceeds the Slurm CPU allocation')
    if (not vocab_sizes or len(set(vocab_sizes)) != len(vocab_sizes) or min(vocab_sizes) < 257
            or not 1 <= repeats <= 3 or workers < 1):
        raise ValueError('Use distinct vocabulary sizes >=257, one to three repeats, and positive workers')
    alpha_mixtures(alphas)
    output.mkdir(parents=True, exist_ok=resume)
    if (output/'summary.json').exists():
        raise ValueError('This sweep is already complete')
    prepared = json.loads((source/'manifest.json').read_text())
    assert prepared['record_disjoint'] and prepared['record_deduplication']
    for f in prepared['files']:
        with Path(f['path']).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == f['sha256']
    auxiliary = max(vocab_sizes)+max(4000, 2*epsilon)
    manifest = {'source': str(source), 'previous_run': str(previous), 'vocab_sizes': vocab_sizes,
        'alphas': alphas, 'alpha_definition': 'English UTF-8 byte fraction; other three training weights equal',
        'estimator_prior': 'unconstrained four-language simplex; equal remainder is not supplied to inference',
        'repeats': repeats, 'joint_seeds': list(range(repeats)), 'reference_ids': list(range(repeats)),
        'joint_bytes': joint_bytes, 'reference_bytes_per_language': reference_bytes,
        'epsilon': epsilon, 'tail': tail, 'auxiliary_vocab_size': auxiliary,
        'prepared_manifest_sha256': hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
        'workers': workers, 'code_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path('infer_mixture.py'), Path('train_mixed_tokenizer.py'), Path('script_examples/check_head_stability.py')]}}
    if resume:
        old = json.loads((output/'manifest.json').read_text())
        assert {k:v for k,v in old.items() if k not in {'workers','code_sha256'}} == {
            k:v for k,v in manifest.items() if k not in {'workers','code_sha256'}}
        save_json(output/'resume_manifest.json', manifest)
    else:
        save_json(output/'manifest.json', manifest)
        for filename in manifest['code_sha256']:
            path = Path(filename)
            target = output/'code_snapshot'/(path.relative_to(Path.cwd()) if path.is_absolute() else path)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(path, target)
    shared = output/'shared_references'
    languages = ['en','ru','el','he']

    def reference_job(repeat, lang):
        old_folder = previous/'reference_models'/f'seed_{repeat}'/lang
        old_meta = json.loads((old_folder/'meta.json').read_text())
        assert old_meta['total_bytes'] == reference_bytes
        assert all(n == 1 for n in old_meta['train_files'].values())
        target = shared/'reference_models'/f'seed_{repeat}'/lang
        if not (resume and (target/'tokenizer.json').exists()):
            log = shared/'logs'/f'seed_{repeat}'/(lang+'.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a') as stream:
                train_file_sample(source/'references'/f'seed_{repeat}', target, [lang], reference_bytes,
                    old_meta['seed'], auxiliary, stream, meta=old_meta, no_repeat=True)
        meta = json.loads((target/'meta.json').read_text())
        assert meta['train_files'] == old_meta['train_files'] and meta['byte_count'] == old_meta['byte_count']
        assert meta['vocab_size_requested'] == auxiliary
        full = model_merges(Tokenizer.from_file(str(target/'tokenizer.json')))
        old_merges = model_merges(Tokenizer.from_file(str(old_folder/'tokenizer.json')))
        assert full[:len(old_merges)] == old_merges, 'Native BPE trajectory changed with the vocabulary limit'
        sample = shared/'references'/f'seed_{repeat}'/lang/'sample.txt'
        old_sample = previous/'references'/f'seed_{repeat}'/lang/'sample.txt'
        sample.parent.mkdir(parents=True, exist_ok=True)
        if not sample.exists():
            sample.symlink_to(old_sample)
        assert sample.resolve() == old_sample.resolve()
        assert sample.stat().st_size == meta['byte_count'][lang]
        return {'repeat': repeat, 'language': lang, 'native_8k_prefix_matches': True,
                'reference_bytes': sample.stat().st_size, 'vocab_actual': meta['vocab_size_actual']}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(reference_job, repeat, lang) for repeat in range(repeats) for lang in languages]
        reference_checks = [job.result() for job in jobs]
    if not (shared/'validation.json').exists():
        save_json(shared/'validation.json', reference_checks)
    parallel_repeats = min(repeats, workers)
    per_repeat_workers = max(1, workers//parallel_repeats)
    with ProcessPoolExecutor(max_workers=parallel_repeats, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(sweep_repeat, source, output, repeat, vocab_sizes, alphas, shared,
                    epsilon, tail, joint_bytes, reference_bytes, per_repeat_workers, resume)
                for repeat in range(repeats)]
        cohorts = [cohort for job in jobs for cohort in job.result()]
    rows = []
    for cohort in cohorts:
        for original in cohort['trials']:
            row = dict(original, vocab_size=cohort['vocab_limit'], joint_seed=cohort['joint_seed'])
            row['alpha_requested'] = next(weights[0] for label,weights in alpha_mixtures(alphas) if label == row['mixture'])
            for solution in row['solutions'].values():
                estimate = solution['estimate']
                solution['alpha_absolute_error'] = (abs(estimate['en']-row['alpha_actual']['en'])
                                                     if estimate is not None else None)
            rows.append(row)

    def metrics(selected, name):
        scored = [r['solutions'][name] for r in selected if r['solutions'][name]['alpha_absolute_error'] is not None]
        errors = [s['alpha_absolute_error'] for s in scored]
        return {'trials': len(selected), 'scored_trials': len(scored),
            'alpha_mae': sum(errors)/len(errors) if errors else None,
            'alpha_rmse': math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None,
            'mixture_mae': sum(s['mean_absolute_error'] for s in scored)/len(scored) if scored else None,
            'alpha_absolute_error_min': min(errors, default=None), 'alpha_absolute_error_max': max(errors, default=None)}

    by_vocab = {str(size): {name: metrics([r for r in rows if r['vocab_size']==size], name)
                           for name in ['linear_slack','squared_hinge']} for size in sorted(vocab_sizes)}
    cells = [{'vocab_size': size, 'alpha': alpha,
              'metrics': {name: metrics([r for r in rows if r['vocab_size']==size and r['alpha_requested']==alpha], name)
                          for name in ['linear_slack','squared_hinge']}}
             for size in sorted(vocab_sizes) for alpha in sorted(alphas)]
    summary = {'configuration': manifest, 'trials': rows, 'by_vocab': by_vocab, 'by_vocab_alpha': cells,
        'status_counts': dict(Counter(r['status'] for r in rows)),
        'note': 'Two paired sampling seeds by default. Reference record pools differ across repeats; joint samples can overlap. Ranges over repeats are descriptive, not confidence intervals.'}
    save_json(output/'summary.json', summary)
    with (output/'results.csv').open('x') as stream:
        fields = ['vocab_size','joint_seed','reference_seed','objective','status','alpha_requested',
                  'alpha_actual','alpha_estimated','alpha_absolute_error','mixture_mae']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for name,fit in row['solutions'].items():
                writer.writerow({'vocab_size': row['vocab_size'], 'joint_seed': row['joint_seed'],
                    'reference_seed': row['reference_seed'], 'objective': name, 'status': row['status'],
                    'alpha_requested': row['alpha_requested'], 'alpha_actual': row['alpha_actual']['en'],
                    'alpha_estimated': fit['estimate']['en'] if fit['estimate'] is not None else None,
                    'alpha_absolute_error': fit['alpha_absolute_error'], 'mixture_mae': fit['mean_absolute_error']})
    plot_vocabulary_sweep(summary, output)
    return summary


def plot_vocabulary_sweep(summary, output):
    os.environ.setdefault('MPLCONFIGDIR', str(output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,4.5),sharex=True,sharey=True)
    for ax,name,title in zip(axes,['linear_slack','squared_hinge'],['Linear frequency slack','Squared normalized hinge']):
        for size in sorted(summary['configuration']['vocab_sizes']):
            xs,ys,lower,upper = [],[],[],[]
            for cell in summary['by_vocab_alpha']:
                if cell['vocab_size'] != size or cell['metrics'][name]['alpha_mae'] is None:
                    continue
                m = cell['metrics'][name]
                xs.append(cell['alpha']); ys.append(m['alpha_mae'])
                lower.append(max(0., m['alpha_mae']-m['alpha_absolute_error_min']))
                upper.append(max(0., m['alpha_absolute_error_max']-m['alpha_mae']))
            ax.errorbar(xs,ys,yerr=[lower,upper],marker='o',capsize=3,label=f'{size//1000}k')
        ax.set_title(title); ax.set_xlabel('English training byte fraction α'); ax.grid(alpha=.25)
        ax.legend(title='Joint vocabulary')
    axes[0].set_ylabel('Absolute error in estimated English α')
    fig.suptitle('Vocabulary and mixture sweep — mean and range over sampling seeds')
    fig.tight_layout()
    fig.savefig(output/'alpha_error.png',dpi=180)
    fig.savefig(output/'alpha_error.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('experiments/opus100_en_ru/paper_setup/head_stability'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pool', choices=['train', 'reference'], default='train')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--epsilon', type=int, default=1024)
    parser.add_argument('--tail', type=int, default=32)
    parser.add_argument('--disjoint-control-from', type=Path,
                        help='Instead run a separate script-pure mechanism control from this joint model')
    parser.add_argument('--sampling-control-from', type=Path,
                        help='Evaluate independent sampling, using this prior disjoint control as baseline')
    parser.add_argument('--sampling-corpus', type=Path,
                        help='Raw en/ru shard pool to purify and independently sample')
    parser.add_argument('--multilingual-corpus', type=Path,
                        help='Run the en/ru/el/he control from these four raw language shard directories')
    parser.add_argument('--resume', action='store_true', help='Resume an incomplete multilingual run after verifying inputs')
    parser.add_argument('--prepare-opus-training', type=Path, help='Prepare full OPUS train Parquet files from this raw directory')
    parser.add_argument('--prepared-pools', action='store_true', help='Use prepared record-disjoint joint/reference pools without repetition')
    parser.add_argument('--joint-bytes', type=int, default=1000000)
    parser.add_argument('--reference-bytes', type=int, default=500000)
    parser.add_argument('--workers', type=int, default=1, help='Explicit number of single-thread workers within the Slurm allocation')
    parser.add_argument('--vocab-sweep', help='Comma-separated joint vocabulary sizes')
    parser.add_argument('--alpha-grid', default='0.1,0.25,0.5,0.75,0.9')
    parser.add_argument('--sweep-repeats', type=int, default=2)
    parser.add_argument('--reuse-references-from', type=Path, help='Prior larger-data run whose exact 5 MB reference draws are reused')
    args = parser.parse_args()
    if min(args.seeds, args.epsilon, args.tail, args.joint_bytes, args.reference_bytes, args.workers) < 1:
        parser.error('seeds, epsilon, and tail must be positive')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run replay inside a Slurm allocation')
    if args.prepare_opus_training is not None:
        prepare_opus_training(args.prepare_opus_training, args.output)
        return
    if args.vocab_sweep is not None:
        if not args.prepared_pools or args.multilingual_corpus is None or args.reuse_references_from is None:
            parser.error('Sweeps require --multilingual-corpus, --prepared-pools, and --reuse-references-from')
        result = vocabulary_sweep(args.multilingual_corpus, args.output, args.reuse_references_from,
            vocab_sizes=[int(v) for v in args.vocab_sweep.split(',')],
            alphas=[float(a) for a in args.alpha_grid.split(',')], repeats=args.sweep_repeats,
            joint_bytes=args.joint_bytes, reference_bytes=args.reference_bytes,
            epsilon=args.epsilon, tail=args.tail, workers=args.workers, resume=args.resume)
        print(json.dumps(result['by_vocab']), flush=True)
        return
    if args.multilingual_corpus is not None:
        if args.sampling_control_from is not None or args.disjoint_control_from is not None:
            parser.error('Select only one control mode')
        result = multilingual_control(args.multilingual_corpus, args.output, args.seeds, args.epsilon, args.tail,
                                      resume=args.resume, prepared=args.prepared_pools,
                                      joint_bytes=args.joint_bytes, reference_bytes=args.reference_bytes, workers=args.workers)
        print(json.dumps({'metrics': result['metrics'], 'status_counts': result['status_counts']}), flush=True)
        return
    if args.sampling_control_from is not None:
        if args.sampling_corpus is None or args.disjoint_control_from is not None:
            parser.error('Sampling mode requires --sampling-corpus and no --disjoint-control-from')
        result = sampling_control(args.sampling_control_from, args.sampling_corpus, args.output,
                                  args.seeds, args.epsilon, args.tail)
        print(json.dumps({'metrics': result['metrics'], 'status_counts': result['status_counts']}), flush=True)
        return
    if args.disjoint_control_from is not None:
        result = disjoint_control(args.disjoint_control_from, args.output, args.epsilon, args.tail)
        print(json.dumps({'known_alpha': result['known_alpha'],
                          'projection_matches': {lang: result['languages'][lang]['projection']['exact_projection_match'] for lang in ['en', 'ru']},
                          'rank_implied_boundary': result['rank_implied_boundary'],
                          'membership_tail_boundary': result['membership_tail_boundary']}), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    study = json.loads((args.study / 'summary.json').read_text())
    lookup = {(r['pool'], r['case'], r['seed']): Path(r['folder']) for r in study['samples']}
    fingerprints = {(r['pool'], r['case'], r['seed']): r['sample_sha256'] for r in study['samples']}
    cases = []
    for seed in range(args.seeds):
        folders = {case: lookup[args.pool, case, seed] for case in ['joint', 'en', 'ru']}
        for case, folder in folders.items():
            meta = json.loads((folder / 'meta.json').read_text())
            if sample_fingerprint(meta) != fingerprints[args.pool, case, seed]:
                raise ValueError(f'Training input changed since model construction: {folder}')
        result = check_case(folders, (args.study.parent / args.pool).resolve(), args.epsilon, args.tail)
        result.update({'seed': seed, 'joint_model': str(folders['joint']),
                       'historical_input_fingerprints_verified': True})
        (args.output / f'seed_{seed}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        cases.append(result)
        print(json.dumps({'seed': seed, 'alpha': result['known_alpha'],
                          'projection_prefixes': {l: result['languages'][l]['projection']['exact_pair_prefix']
                                                  for l in ['en', 'ru']},
                          'rank_implied_boundary': result['rank_implied_boundary'],
                          'membership_tail_boundary': result['membership_tail_boundary']}), flush=True)
    summary = {'oracle': True, 'pool': args.pool, 'vocab_limit': 8000, 'epsilon': args.epsilon,
               'analysis_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'tail': args.tail, 'known_alpha': 'approximately 0.5; sizes deliberately revealed',
               'description': 'Independent tokenizers trained on exact joint marginal multisets; no minimum-violation fallback.',
               'cases': cases,
               'exact_projection_matches': {l: sum(c['languages'][l]['projection']['exact_projection_match'] for c in cases)
                                             for l in ['en', 'ru']},
               'rank_implied_bounds_cover_alpha': sum(c['rank_implied_boundary']['contains_known_alpha'] for c in cases),
               'membership_tail_bounds_cover_alpha': sum(c['membership_tail_boundary']['contains_known_alpha'] for c in cases)}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
