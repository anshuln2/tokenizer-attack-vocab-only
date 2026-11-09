"""
Train byte-level BPE on language file mixtures with byte-based proportions.
"""

import os
from pathlib import Path
import time
import re
import json
import math
import random
from collections import defaultdict, Counter
from tqdm import tqdm
import click
from utils import ensure_dir, truncate_file


def sample_from_unit_simplex(n, M=10000):
    """
    Smith & Trombe algorithm as described in https://www.cs.cmu.edu/~nasmith/papers/smith+tromble.tr04.pdf
    """
    x = random.sample(range(1, M), n - 1)
    x = [0] + sorted(x) + [M]
    new_x = []
    for i in range(1, len(x)):
        new_x.append((x[i] - x[i - 1]) / M)
    return new_x


@click.command()
@click.option('--languages', type=str, help='Comma-separated language subdirectories; otherwise sample them.')
@click.option('--alpha', type=click.FloatRange(0, 1), help='Byte fraction of the first of two explicit languages.')
@click.option('--weights', type=str, help='Comma-separated byte fractions for explicit languages, summing to one.')
@click.option('--no_repeat', is_flag=True, help='Reject byte budgets that require repeating source files.')
@click.option('--vocab_size', type=click.IntRange(min=1), default=30000, show_default=True)
@click.option('--seed', type=int, default=0, show_default=True)
@click.option(
    '--output_dir',
    type=str,
    help='Where to save trained tokenizers, e.g., data/mixed_languages/n_10/0.'
)
@click.option(
    '--use_spm',
    type=bool,
    default=False,
    help='Whether to use SentencePiece library for training. Default is tokenizers.'
)
@click.option(
    '--num_categories',
    type=int,
    default=10,
    help='Number of languages to include in the mixed tokenizer training set. Weights will be sampled.'
)
@click.option(
    '--total_bytes',
    type=click.IntRange(min=1),
    default=10**10,
    help='The maximum number of bytes to use for tokenizer training.'
)
@click.option(
    '--corpus_dir',
    type=str,
    default='/gscratch/scrubbed/alisaliu/oscar-corpus/processed',
    help='Directory containing subdirectories for each category, to use for training the tokenizer.'
)
@click.option(
    '--use_wiki_languages',
    type=bool,
    default=False,
    help="Whether to use only the set of languages available in RedPajama's wikipedia split. This is used for the distribution shift experiment."
)
@click.option(
    '--size_threshold',
    type=int,
    default=None,
    help='If specified, we will only use languages with byte counts above this threshold. This is used for the data size ablation.'
)
def main(
    output_dir: str,
    use_spm: bool,
    num_categories: int,
    total_bytes: int,
    corpus_dir: str,
    use_wiki_languages: bool,
    size_threshold: int,
    languages: str,
    alpha: float,
    weights: str,
    no_repeat: bool,
    vocab_size: int,
    seed: int,
):
    corpus_dir = Path(corpus_dir)
    if not output_dir:
        raise click.UsageError('--output_dir is required')
    output_dir = Path(output_dir)
    random.seed(seed)
    explicit_languages = None
    if languages is not None:
        explicit_languages = [lang.strip() for lang in languages.split(',')]
        if (not explicit_languages or len(set(explicit_languages)) != len(explicit_languages)
                or any(not lang or Path(lang).name != lang or lang in {'.', '..'}
                       for lang in explicit_languages)):
            raise click.UsageError('--languages must name distinct language subdirectories')
        if use_wiki_languages or size_threshold is not None:
            raise click.UsageError('--languages cannot be combined with language-sampling filters')
    if alpha is not None:
        if not 0 <= alpha <= 1 or explicit_languages is None or len(explicit_languages) != 2:
            raise click.UsageError('--alpha requires two explicit languages and a finite fraction')
    explicit_weights = None
    if weights is not None:
        try:
            explicit_weights = [float(value) for value in weights.split(',')]
        except ValueError as error:
            raise click.UsageError('--weights must contain numeric byte fractions') from error
        if (alpha is not None or explicit_languages is None or len(explicit_weights) != len(explicit_languages)
                or any(not math.isfinite(w) or w < 0 for w in explicit_weights)
                or not math.isclose(sum(explicit_weights), 1., rel_tol=0., abs_tol=1e-9)):
            raise click.UsageError('--weights requires matching explicit languages, nonnegative fractions summing to one, and no --alpha')
    if (output_dir / 'tokenizer.json').exists() or (output_dir / 'merges.txt').exists():
        raise click.ClickException(f'Refusing to overwrite a trained tokenizer in {output_dir}')
    corpus_dir = corpus_dir.resolve()
    output_dir = output_dir.resolve()
    ensure_dir(output_dir)
    print(f'We are training a tokenizer for {output_dir}', flush=True)

    # If meta.json exists, use the mixture and files from there.
    if os.path.exists(output_dir / 'meta.json'):
        print('Output directory contains meta.json, so we will use the languages and weights from there.', flush=True)
        meta = json.load(open(output_dir / 'meta.json'))
        byte_counts = meta['byte_count']
        if not sum(byte_counts.values()):
            raise click.ClickException('Existing meta.json has no training bytes')
        languages = byte_counts.keys()
        weights = [v / sum(byte_counts.values()) for v in byte_counts.values()]
        if explicit_languages is not None and list(languages) != explicit_languages:
            raise click.UsageError('Existing meta.json has different languages')
        if alpha is not None and abs(weights[0] - alpha) > 4 / sum(byte_counts.values()):
            raise click.UsageError('Existing meta.json has a different mixture')
        if explicit_weights is not None and any(abs(a-b) > 4 / sum(byte_counts.values())
                                               for a, b in zip(weights, explicit_weights)):
            raise click.UsageError('Existing meta.json has a different mixture')
        train_files = meta['train_files']
        if no_repeat and any(count != 1 for count in train_files.values()):
            raise click.UsageError('Saved inputs contain repeated files despite --no_repeat')
        text_files = []
        for file, count in train_files.items():
            # file = file.replace('/gscratch/scrubbed/alisaliu/redpajama/github', '/gscratch/xlab/alisaliu/redpajama/github')
            if not os.path.exists(file):
                assert 'truncated' in file, f'{file} not found'
                untruncated_file = re.sub(r'_truncated_\d+', '', file)
                if not os.path.exists(untruncated_file):
                    raise click.ClickException(f'Missing saved training input: {file}')
                wanted_filesize = int(re.search(r'_truncated_(\d+)', file).group(1))
                prefix_dir = output_dir / '.training_inputs'
                ensure_dir(prefix_dir)
                prefix_file = prefix_dir / Path(file).name
                truncate_file(untruncated_file, wanted_filesize, output_filename=prefix_file)
                file = str(prefix_file)
            text_files.extend([file] * count)

    # Else, sample languages and weights.
    else:
        if explicit_languages is not None:
            languages = explicit_languages
        elif use_wiki_languages:
            print('Using only languages available in RedPajama wikipedia split.', flush=True)
            languages = random.sample(os.listdir('/gscratch/xlab/alisaliu/redpajama/wikipedia'), num_categories)
        elif size_threshold:
            from constants import keyword_to_mixture_type
            for keyword in keyword_to_mixture_type:
                if keyword in str(output_dir):
                    CATEGORY_SIZES = keyword_to_mixture_type[keyword]

            all_languages = [lang for lang, size in CATEGORY_SIZES.items() if size > size_threshold]
            languages = random.sample(all_languages, num_categories)
            print(f'Using the {len(all_languages)} languages with at least {size_threshold} bytes of text.', flush=True)
        else:
            languages = random.sample(sorted(p.name for p in corpus_dir.iterdir() if p.is_dir()), num_categories)

        weights = (explicit_weights if explicit_weights is not None else
                   [alpha, 1 - alpha] if alpha is not None else sample_from_unit_simplex(len(languages)))
        print(f'Intended language distribution: {({l: w for l, w in zip(languages, weights)})}', flush=True)

        tqdm_bar = tqdm(total=total_bytes, desc='Loading text data')
        text_files, byte_counts = defaultdict(list), defaultdict(int)

        # Get text data for each language, duplicating as necessary until byte_counts for each language is met.
        for lang_code, weight in zip(languages, weights):
            target_bytes = int(weight * total_bytes)
            byte_counts[lang_code] = 0
            language_files = sorted(p.name for p in (corpus_dir / lang_code).glob('*.txt')
                                    if 'truncated' not in p.name and p.stat().st_size > 0)
            if target_bytes and not language_files:
                raise click.ClickException(f'No nonempty text files in {corpus_dir / lang_code}')
            available = sum((corpus_dir / lang_code / name).stat().st_size for name in language_files)
            if no_repeat and target_bytes > available:
                raise click.ClickException(f'{lang_code}: requested {target_bytes} bytes but only {available} available; repetition disabled')
            random.shuffle(language_files)
            counter = 0
            while byte_counts[lang_code] < target_bytes:
                fname = language_files[counter % len(language_files)]
                filesize = os.path.getsize(corpus_dir / lang_code / fname)
                if byte_counts[lang_code] + filesize <= target_bytes:
                    text_files[lang_code].append(str(corpus_dir / lang_code / fname))
                    byte_counts[lang_code] += filesize
                    tqdm_bar.update(filesize)
                else:
                    # Keep the final file's prefix; never modify the source corpus.
                    wanted_filesize = target_bytes - byte_counts[lang_code]
                    prefix_dir = output_dir / '.training_inputs'
                    ensure_dir(prefix_dir)
                    prefix_file = prefix_dir / f'{lang_code}_{fname[:-4]}_truncated_{wanted_filesize}.txt'
                    actual_bytes = truncate_file(
                        corpus_dir / lang_code / fname, wanted_filesize,
                        output_filename=prefix_file,
                    )
                    text_files[lang_code].append(str(prefix_file))
                    byte_counts[lang_code] += actual_bytes
                    tqdm_bar.update(actual_bytes)
                counter += 1

        # Write metadata.
        text_files = [f for lang_files in text_files.values() for f in lang_files]
        with open(output_dir / 'meta.json', 'w') as fo:
            meta = {}
            meta['byte_count'] = byte_counts
            meta['total_bytes'] = total_bytes
            meta['train_files'] = Counter(text_files)
            meta['seed'] = seed
            meta['mixture_unit'] = 'utf8_bytes'
            meta['languages'] = list(languages)
            meta['requested_weights'] = dict(zip(languages, weights))
            meta['requested_byte_count'] = {lang: int(w * total_bytes) for lang, w in zip(languages, weights)}
            meta['sampling'] = ('shuffled files without replacement, final file prefix' if no_repeat else
                                'shuffled files, repeated if needed, final file prefix')
            json.dump(meta, fo, indent=5)

    realized_total = sum(byte_counts.values())
    if not realized_total:
        raise click.UsageError('--total_bytes is too small for the requested mixture')
    meta['train_files'] = Counter(text_files)
    meta['byte_count'] = byte_counts
    meta['total_bytes_actual'] = realized_total
    meta['realized_weights'] = {lang: count / realized_total for lang, count in byte_counts.items()}
    meta['mixture_unit'] = 'utf8_bytes'
    meta['repetition_allowed'] = not no_repeat
    meta.setdefault('seed', seed)
    print(f'Real language distribution: {byte_counts}', flush=True)

    # Train tokenizer
    start_time = time.time()

    if not use_spm:
        from utils import train_tokenizer_or_dump_frequencies
        print('Training with HF tokenizers...')
        tokenizer = train_tokenizer_or_dump_frequencies(text_files, vocab_size=vocab_size)
        tokenizer.model.save(str(output_dir))
        tokenizer.save(str(output_dir / 'tokenizer.json'))
        with (output_dir / 'vocab_only.json').open('w', encoding='utf-8') as stream:
            json.dump(sorted(token for token in tokenizer.get_vocab() if token != '[UNK]'),
                      stream, ensure_ascii=False, indent=2)
        import tokenizers
        meta['tokenizers_version'] = tokenizers.__version__
        meta['vocab_size_requested'] = vocab_size
        meta['vocab_size_actual'] = tokenizer.get_vocab_size()
        meta['vocab_only_excludes'] = ['[UNK]']
        meta['pre_tokenizer'] = json.loads(tokenizer.to_str())['pre_tokenizer']
    else:
        from utils import train_tokenizer_spm
        print('Training with SentencePiece...')
        train_tokenizer_spm(text_files, output_dir)

    print(f'Train time: {time.time() - start_time}', flush=True)

    # Create an empty directory for each language (this will be helpful later)
    for lang_code in languages:
        ensure_dir(output_dir / lang_code)

    print('Tokenizer info saved to ' + str(output_dir), flush=True)

    # Retain the small final prefixes so meta.json identifies actual training input.
    with (output_dir / 'meta.json').open('w', encoding='utf-8') as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=5)


if __name__ == '__main__':
    main()
