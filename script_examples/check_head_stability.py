"""Resample paper-style file mixtures and measure tokenizer head stability.

Run from the repository root with python -m script_examples.check_head_stability.
Models, pairwise measurements, summaries, and a plot are retained under output.
"""

import argparse
from collections import Counter
import hashlib
from itertools import combinations, product
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from infer_mixture import model_merges
import tokenizers
from tokenizers import Tokenizer


def read_model(folder):
    tokenizer = Tokenizer.from_file(str(Path(folder) / 'tokenizer.json'))
    merges = model_merges(tokenizer)
    seen, learned = {'[UNK]'}, []
    for left, right in merges:
        token = left + right
        if token not in seen:
            seen.add(token)
            learned.append(token)
    return {'merges': merges, 'learned': learned, 'vocab_size': tokenizer.get_vocab_size()}


def compare_models(first, second, heads):
    a, b = first['merges'], second['merges']
    full_a, full_b = set(first['learned']), set(second['learned'])
    common_prefix = 0
    for left, right in zip(a, b):
        if left != right:
            break
        common_prefix += 1
    curve = []
    for k in heads:
        if min(len(first['learned']), len(second['learned']), len(a), len(b)) < k:
            continue
        x, y = set(first['learned'][:k]), set(second['learned'][:k])
        curve.append({'k': k, 'token_overlap': len(x & y) / k,
                      'head_in_other_full_vocab': (len(x & full_b) + len(y & full_a)) / (2 * k),
                      'same_rank_merge_fraction': sum(x == y for x, y in zip(a[:k], b[:k])) / k})
    x, y = set(first['learned']), set(second['learned'])
    return {'exact_merge_prefix': common_prefix, 'curve': curve,
            'membership_prefix_a_in_b': next((i for i, t in enumerate(first['learned']) if t not in full_b), len(first['learned'])),
            'membership_prefix_b_in_a': next((i for i, t in enumerate(second['learned']) if t not in full_a), len(second['learned'])),
            'full_learned_token_overlap': 2 * len(x & y) / (len(x) + len(y))}


def distribution(values):
    return {'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values)}


def summarize(pairs, heads):
    curves = []
    for k in heads:
        rows = [point for pair in pairs for point in pair['curve'] if point['k'] == k]
        if rows:
            curves.append({'k': k, 'pairs': len(rows),
                           'token_overlap': distribution([r['token_overlap'] for r in rows]),
                           'head_in_other_full_vocab': distribution([r['head_in_other_full_vocab'] for r in rows]),
                           'same_rank_merge_fraction': distribution([r['same_rank_merge_fraction'] for r in rows])})
    return {'pairs': len(pairs), 'curve': curves,
            'exact_merge_prefix': distribution([p['exact_merge_prefix'] for p in pairs]),
            'membership_prefix': distribution([p[key] for p in pairs for key in
                                               ['membership_prefix_a_in_b', 'membership_prefix_b_in_a']]),
            'full_learned_token_overlap': distribution([p['full_learned_token_overlap'] for p in pairs])}


def sample_fingerprint(meta):
    # Count content with multiplicity; file order and paths do not change pair counts.
    pieces = Counter()
    for filename, count in meta['train_files'].items():
        raw = Path(filename).read_bytes()
        pieces[(hashlib.sha256(raw).hexdigest(), len(raw))] += count
    return hashlib.sha256(json.dumps(sorted((h, n, c) for (h, n), c in pieces.items())).encode()).hexdigest()


def train(corpus, output, languages, total_bytes, seed, vocab_size, log, meta=None, alpha=0.5, weights=None,
          no_repeat=False):
    if meta is not None:
        output.mkdir(parents=True)
        (output / 'meta.json').write_text(json.dumps(meta))
    cmd = [sys.executable, 'train_mixed_tokenizer.py', '--corpus_dir', str(corpus),
           '--output_dir', str(output), '--languages', ','.join(languages),
           '--total_bytes', str(total_bytes), '--vocab_size', str(vocab_size), '--seed', str(seed)]
    if weights is not None:
        cmd += ['--weights', ','.join(str(w) for w in weights)]
    elif len(languages) == 2:
        cmd += ['--alpha', str(alpha)]
    if no_repeat:
        cmd += ['--no_repeat']
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def marginal_meta(joint_meta, language, corpus):
    files = {}
    for filename, count in joint_meta['train_files'].items():
        path = Path(filename)
        if path.parent == (corpus / language).resolve() or (
                path.parent.name == '.training_inputs' and path.name.startswith(language + '_')):
            files[filename] = count
    byte_count = sum(Path(f).stat().st_size * n for f, n in files.items())
    assert byte_count == joint_meta['byte_count'][language]
    return {'train_files': files, 'byte_count': {language: byte_count},
            'total_bytes': byte_count, 'seed': joint_meta['seed'],
            'sampling': 'exact marginal of fixed-alpha joint file sample'}


def plot(summary, output):
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey='row')
    comparisons = [('within_train', 'Within training pool'),
                   ('within_reference', 'Within reference pool'),
                   ('cross_split', 'Across OPUS splits')]
    for column, case in enumerate(['en', 'ru', 'joint']):
        for comparison, label in comparisons:
            curve = summary['comparisons'][case][comparison]['curve']
            for row, metric in enumerate(['token_overlap', 'head_in_other_full_vocab', 'same_rank_merge_fraction']):
                axes[row, column].plot([p['k'] for p in curve],
                                       [p[metric]['mean'] for p in curve], marker='.', label=label)
                axes[row, column].set_xscale('log')
                axes[row, column].set_ylim(0, 1.03)
                axes[row, column].grid(alpha=0.2)
        axes[0, column].set_title({'en': 'English only', 'ru': 'Russian only', 'joint': 'Joint, alpha = 0.5'}[case])
        axes[2, column].set_xlabel('Head size k')
    axes[0, 0].set_ylabel('Learned token set overlap')
    axes[1, 0].set_ylabel('Head present in other full vocab')
    axes[2, 0].set_ylabel('Same-rank merge agreement')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('BPE head stability across sampled file mixtures (8k vocabulary limit)')
    fig.tight_layout()
    fig.savefig(output / 'head_stability.png', dpi=180)
    fig.savefig(output / 'head_stability.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=Path('experiments/opus100_en_ru/paper_setup'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--total-bytes', type=int, default=1_000_000)
    parser.add_argument('--vocab-size', type=int, default=8000)
    args = parser.parse_args()
    if args.seeds < 2 or args.total_bytes < 2 or args.vocab_size < 2:
        parser.error('Need at least two seeds and positive corpus/vocabulary budgets')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run training inside a Slurm allocation')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    heads = [10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 6000]
    groups, records = {}, []
    with (args.output / 'training.log').open('w') as log:
        for pool in ['train', 'reference']:
            corpus = (args.experiment / pool).resolve()
            for seed in range(args.seeds):
                joint = args.output / 'models' / pool / 'joint' / f'seed_{seed}'
                existing = args.experiment / 'joint_v8000/runs/alpha_050/seed_0'
                if pool == 'train' and seed == 0 and args.vocab_size == 8000 and args.total_bytes == 1_000_000:
                    joint = existing.resolve()
                else:
                    train(corpus, joint, ['en', 'ru'], args.total_bytes, seed, args.vocab_size, log)
                joint_meta = json.loads((joint / 'meta.json').read_text())
                assert abs(joint_meta['realized_weights']['en'] - 0.5) < 4 / args.total_bytes
                for case in ['joint', 'en', 'ru']:
                    folder = joint
                    if case != 'joint':
                        folder = args.output / 'models' / pool / case / f'seed_{seed}'
                        meta = marginal_meta(joint_meta, case, corpus)
                        train(corpus, folder, [case], meta['total_bytes'], seed, args.vocab_size, log, meta)
                    meta = json.loads((folder / 'meta.json').read_text())
                    model = read_model(folder)
                    assert model['vocab_size'] == args.vocab_size
                    groups.setdefault((pool, case), []).append(model)
                    records.append({'pool': pool, 'case': case, 'seed': seed, 'folder': str(folder),
                                    'byte_count': meta['byte_count'], 'sample_sha256': sample_fingerprint(meta)})
                print(f'Finished pool={pool}, seed={seed}: joint + two marginals', flush=True)
        # Repeat the identical joint sample to distinguish sampling from training variability.
        original = Path(records[0]['folder'])
        repeat = args.output / 'models' / 'repeat_control'
        meta = json.loads((original / 'meta.json').read_text())
        train((args.experiment / 'train').resolve(), repeat, ['en', 'ru'],
              args.total_bytes, meta['seed'], args.vocab_size, log, meta)
        control = compare_models(read_model(original), read_model(repeat), heads)
    comparisons, pairwise = {}, {}
    for case in ['en', 'ru', 'joint']:
        comparisons[case], pairwise[case] = {}, {}
        for label, samples in [
                ('within_train', combinations(groups['train', case], 2)),
                ('within_reference', combinations(groups['reference', case], 2)),
                ('cross_split', product(groups['train', case], groups['reference', case]))]:
            pairs = [compare_models(a, b, heads) for a, b in samples]
            comparisons[case][label] = summarize(pairs, heads)
            pairwise[case][label] = pairs
    summary = {'joint_alpha': 0.5, 'vocab_limit': args.vocab_size,
               'joint_training_bytes': args.total_bytes, 'seeds': list(range(args.seeds)),
               'tokenizers_version': tokenizers.__version__,
               'analysis_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'metric': 'First k distinct merge-produced tokens; exclude initial alphabet and UNK. Overlap = intersection/k.',
               'sampling': 'Paper file shuffling/repetition/final-prefix selection. Monolingual inputs are exact marginals of the matching joint sample.',
               'limitations': 'Small fixed OPUS pools are reused. Within-pool resampling is correlated and repeats corpus files; across-split comparisons use separate OPUS splits, not a larger corpus.',
               'samples': records, 'comparisons': comparisons, 'identical_sample_control': control,
               'unique_samples': {pool: {case: len({r['sample_sha256'] for r in records if r['pool'] == pool and r['case'] == case})
                                         for case in ['en', 'ru', 'joint']} for pool in ['train', 'reference']}}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'pairwise.json').write_text(json.dumps(pairwise, indent=2) + '\n')
    plot(summary, args.output)
    print('Saved summary, pairwise measurements, and plot to', args.output, flush=True)


if __name__ == '__main__':
    main()
