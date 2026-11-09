"""Infer a language byte mixture from vocabulary membership and reference text.

The estimator never reads the joint tokenizer, its merge list, or ground truth.
Only the evaluate subcommand reads trial metadata, after saving predictions.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import chdir
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import tokenizers
from tokenizers import Tokenizer

from utils import bytes_to_unicode, train_tokenizer_or_dump_frequencies


BYTE_VALUES = {char: byte for byte, char in bytes_to_unicode().items()}


def classify_token(token, script_a="LATIN", script_b="CYRILLIC"):
    """Classify decoded letters; byte glyphs themselves are not Unicode scripts."""
    return classify_token_scripts(token, {"A": script_a, "B": script_b})


def classify_token_scripts(token, scripts):
    try:
        decoded = bytes(BYTE_VALUES[c] for c in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return "invalid_utf8"
    owners = set()
    for char in decoded:
        if unicodedata.category(char).startswith("L"):
            name = unicodedata.name(char, "")
            owners.add(next((language for language, script in scripts.items()
                             if name.startswith(script + " ")), "other"))
    if not owners:
        return "shared"
    return next(iter(owners)) if len(owners) == 1 else "mixed"


def corpus_files(folder):
    files = sorted(Path(folder).resolve().glob("*.txt"))
    if not files or not sum(p.stat().st_size for p in files):
        raise ValueError(f"No nonempty text corpus in {folder}")
    return files


def corpus_identity(files):
    digest = hashlib.sha256()
    total = 0
    for path in files:
        data = path.read_bytes()
        total += len(data)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest(), total


def model_merges(tokenizer):
    merges = json.loads(tokenizer.to_str())["model"]["merges"]
    return [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]


def tokenizer_prefix(source, vocab_limit):
    """Keep the greedy BPE trajectory through a requested vocabulary size."""
    if vocab_limit < 1 or source.get_vocab_size() < vocab_limit:
        raise ValueError('The source tokenizer is smaller than the requested prefix')
    config = json.loads(source.to_str())
    if config['model']['type'] != 'BPE':
        raise ValueError('Tokenizer prefixes require BPE')
    merges = model_merges(source)
    vocabulary = config['model']['vocab']
    allowed = set(vocabulary) - {a+b for a, b in merges}
    allowed.update(t['content'] for t in config['added_tokens'])
    count = 0
    for left, right in merges:
        if len(allowed) >= vocab_limit:
            break
        allowed.add(left+right)
        count += 1
    prefix_vocab = {t: i for t, i in vocabulary.items() if t in allowed}
    if sorted(prefix_vocab.values()) != list(range(len(prefix_vocab))):
        raise ValueError('The BPE prefix does not have contiguous token IDs')
    config['model']['vocab'] = prefix_vocab
    config['model']['merges'] = config['model']['merges'][:count]
    return Tokenizer.from_str(json.dumps(config))


def monolingual_profile(files, vocab_limit, cache, *, pretrained=None):
    fingerprint, byte_count = corpus_identity(files)
    key = hashlib.sha256(json.dumps({
        "corpus": fingerprint, "vocab_limit": vocab_limit,
        "tokenizers": tokenizers.__version__, "pretokenizer": "Digits(false)+ByteLevel(false,true,true)",
    }, sort_keys=True).encode()).hexdigest()
    folder = Path(cache).resolve() / key
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "tokenizer.json"
    if model_path.exists():
        tokenizer = Tokenizer.from_file(str(model_path))
    else:
        tokenizer = None
        if pretrained is not None:
            source = Tokenizer.from_file(str(pretrained))
            if source.get_vocab_size() >= vocab_limit:
                # BPE's requested vocabulary size only determines when its
                # greedy trajectory stops. Reuse a larger model trained on
                # these exact reference bytes by keeping the corresponding
                # prefix, including redundant merges before the stopping point.
                try:
                    tokenizer = tokenizer_prefix(source, vocab_limit)
                except ValueError:
                    pass
        if tokenizer is None:
            # The custom fork changes behavior if cwd contains a merges.txt file.
            with chdir(folder):
                tokenizer = train_tokenizer_or_dump_frequencies(
                    [str(p) for p in files], vocab_size=vocab_limit)
        tokenizer.save(str(model_path))
    return tokenizer, {
        "corpus_sha256": fingerprint, "bytes": byte_count,
        "files": [str(p) for p in files], "vocab_limit": vocab_limit,
        "vocab_actual": tokenizer.get_vocab_size(), "cache_key": key,
        "saturated": tokenizer.get_vocab_size() < vocab_limit,
        "pretrained_reference_model": str(pretrained) if pretrained is not None else None,
    }


def select_tail(merges, mono_vocab, joint_vocab, language, joint_size,
                epsilon, tail, script_a="LATIN", script_b="CYRILLIC", *, classifier=None):
    if classifier is None:
        classifier = lambda token: classify_token(token, script_a, script_b)
    initial = sum(len(t) == 1 and classifier(t) == language
                  for t in mono_vocab)
    records, seen = [], set()
    for rank, (left, right) in enumerate(merges):
        token = left + right
        if token not in seen and classifier(token) == language:
            records.append({"rank": rank, "token": token, "pair": [left, right],
                            "included": token in joint_vocab})
            seen.add(token)
    # Compare near the prefix length implied by the joint vocabulary, not all
    # missing tokens throughout the monolingual trajectory.
    boundary = max(0, joint_size - initial)
    neighborhood = records[max(0, boundary - tail):boundary + epsilon]
    included = [r for r in neighborhood if r["included"]][-tail:]
    excluded = [r for r in neighborhood if not r["included"]][:tail]
    return included, excluded, {
        "joint_script_tokens": joint_size, "mono_initial_script_tokens": initial,
        "mono_script_merges": len(records), "expected_script_merge_boundary": boundary,
        "neighborhood_size": len(neighborhood),
        "included_candidates": len(included), "excluded_candidates": len(excluded),
        "prefix_missing_tokens": sum(not r["included"] for r in records[:boundary]),
        "present_tokens_beyond_boundary": sum(r["included"] for r in records[boundary:]),
        "script_token_shortfall": max(0, joint_size - initial - len(records)),
    }


def candidate_plans(joint_vocab, corpora, classifier, assignments, cache, epsilon, tail, reference_models=None):
    plans = {}
    for language, folder in corpora.items():
        files = corpus_files(folder)
        script_target = assignments[language] + epsilon
        limit = max(257, script_target)
        while True:
            if reference_models is None:
                mono, profile = monolingual_profile(files, limit, cache)
            else:
                mono, profile = monolingual_profile(files, limit, cache, pretrained=reference_models[language])
            script_actual = sum(classifier(t) == language for t in mono.get_vocab() if t != "[UNK]")
            if script_actual >= script_target or profile["saturated"]:
                break
            limit += max(256, script_target - script_actual)
        profile["script_tokens_target"] = script_target
        profile["script_tokens_actual"] = script_actual
        merges = model_merges(mono)
        included, excluded, diagnostics = select_tail(
            merges, mono.get_vocab(), joint_vocab, language, assignments[language],
            epsilon, tail, classifier=classifier)
        plans[language] = (mono, files, merges, included + excluded, profile, diagnostics)
    return plans


def count_selected_merges(word_counts, merges, selected_ranks):
    """Replay sparse BPE states, counting overlapping pairs BEFORE each merge.

    Merge application is left-to-right and nonoverlapping, just as BPE. Pair
    selection counts overlapping occurrences (e.g. aa occurs 3 times in aaaa).
    Only selected ranks are retained; no all-pairs history is materialized.
    """
    if not selected_ranks:
        return {}
    words = [list(word) for word in word_counts]
    weights = list(word_counts.values())
    counts = Counter()
    positions = defaultdict(set)
    for index, word in enumerate(words):
        pairs = Counter(zip(word, word[1:]))
        for pair, count in pairs.items():
            counts[pair] += count * weights[index]
            positions[pair].add(index)
    observed = {}
    for rank, pair in enumerate(merges[:max(selected_ranks) + 1]):
        pair = tuple(pair)
        if rank in selected_ranks:
            observed[rank] = counts[pair]
        affected = list(positions.get(pair, ()))
        for index in affected:
            old = words[index]
            old_pairs = Counter(zip(old, old[1:]))
            if not old_pairs[pair]:
                continue
            new, cursor = [], 0
            while cursor < len(old):
                if cursor + 1 < len(old) and (old[cursor], old[cursor + 1]) == pair:
                    new.append(pair[0] + pair[1])
                    cursor += 2
                else:
                    new.append(old[cursor])
                    cursor += 1
            new_pairs = Counter(zip(new, new[1:]))
            for changed in old_pairs.keys() | new_pairs.keys():
                counts[changed] += (new_pairs[changed] - old_pairs[changed]) * weights[index]
                if new_pairs[changed]:
                    positions[changed].add(index)
                else:
                    positions[changed].discard(index)
            words[index] = new
    return observed


def selected_frequencies(tokenizer, files, merges, records, byte_count):
    # This is deliberately invoked only after vocabulary-based candidate choice.
    words = Counter()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                words.update(piece for piece, _ in tokenizer.pre_tokenizer.pre_tokenize_str(line))
    counts = count_selected_merges(words, merges, {r["rank"] for r in records})
    return [dict(r, count=counts[r["rank"]], frequency=counts[r["rank"]] / byte_count)
            for r in records]


def linear_slack_minimizers(lower_pairs, upper_pairs):
    """Solve the two-language, per-comparison L1 slack LP exactly in 1D.

    A lower comparison contributes max(0, b - (a+b)*alpha), and an
    upper comparison contributes max(0, (a+b)*alpha - b). The derivative
    increases by a+b at each breakpoint b/(a+b). Keep the full minimizer
    interval, since a linear objective can have a flat minimum.
    """
    events = defaultdict(list)
    for a, b in lower_pairs + upper_pairs:
        events[b / (a + b)].append(a + b)
    target = math.fsum(a + b for a, b in lower_pairs)
    points = sorted(events)
    cumulative = 0.0
    tolerance = 1e-12 * math.fsum(a + b for a, b in lower_pairs + upper_pairs)
    for index, point in enumerate(points):
        cumulative = math.fsum((cumulative, *events[point]))
        if cumulative > target + tolerance:
            return point, point
        if abs(cumulative - target) <= tolerance:
            return point, points[index + 1] if index + 1 < len(points) else 1.0
    raise ArithmeticError("Could not locate the linear slack minimum")


def solve_constraints(a_in, a_out, b_in, b_out, *, objective="squared_hinge"):
    if objective not in {"squared_hinge", "linear_slack"}:
        raise ValueError("Unknown constraint objective")
    if any(not math.isfinite(x) or x < 0 for values in (a_in, a_out, b_in, b_out) for x in values):
        raise ValueError("Frequencies must be finite and nonnegative")
    lower_pairs = [(a, b) for a in a_in for b in b_out if a + b > 0]
    upper_pairs = [(a, b) for a in a_out for b in b_in if a + b > 0]
    lower = [b / (a + b) for a, b in lower_pairs]
    upper = [b / (a + b) for a, b in upper_pairs]
    if not lower or not upper:
        return {"status": "insufficient_evidence", "estimate": None,
                "strict_lower": max(lower, default=0.0),
                "strict_upper": min(upper, default=1.0),
                "lower_constraints": len(lower), "upper_constraints": len(upper),
                "objective": objective}
    lo, hi = max(lower), min(upper)
    status = "feasible" if lo <= hi else "conflicting"
    extra = {}
    if objective == "linear_slack":
        optimal_lo, optimal_hi = linear_slack_minimizers(lower_pairs, upper_pairs)
        estimate = (optimal_lo + optimal_hi) / 2
        extra = {"optimal_alpha_lower": optimal_lo, "optimal_alpha_upper": optimal_hi,
                 "optimal_alpha_width": optimal_hi - optimal_lo,
                 "tie_break": "midpoint of all minimizing alpha values",
                 "slack_sharing": "one nonnegative slack per comparison",
                 "slack_units": "pair occurrences per UTF-8 byte"}
    elif lo <= hi:
        estimate, status = (lo + hi) / 2, "feasible"
    else:
        # Equal weight for each lower/upper comparison after dividing its
        # inequality by a+b. Minimize squared hinge violations on [0,1].
        left, right = 0.0, 1.0
        for _ in range(60):
            mid = (left + right) / 2
            derivative = sum(mid - x for x in lower if mid < x)
            derivative += sum(mid - x for x in upper if mid > x)
            if derivative < 0:
                left = mid
            else:
                right = mid
        estimate, status = (left + right) / 2, "conflicting"
    violation = sum(max(0, x - estimate) ** 2 for x in lower)
    violation += sum(max(0, estimate - x) ** 2 for x in upper)
    slacks = [max(0.0, b - (a + b) * estimate) for a, b in lower_pairs]
    slacks += [max(0.0, (a + b) * estimate - b) for a, b in upper_pairs]
    return {"status": status, "estimate": estimate,
            "objective": objective, **extra,
            "strict_lower": lo, "strict_upper": hi,
            "strict_interval_width": hi - lo if lo <= hi else None,
            "lower_constraints": len(lower), "upper_constraints": len(upper),
            "violated_constraints": sum(estimate < x for x in lower) + sum(estimate > x for x in upper),
            "mean_squared_hinge": violation / (len(lower) + len(upper)),
            "total_linear_slack": math.fsum(slacks),
            "mean_linear_slack": math.fsum(slacks) / len(slacks),
            "max_linear_slack": max(slacks),
            "lower_thresholds": lower, "upper_thresholds": upper}


def estimate(vocab_path, corpus_a, corpus_b, *, cache, epsilon=1024, tail=32,
             script_a="LATIN", script_b="CYRILLIC", objective="squared_hinge"):
    if epsilon < 1 or tail < 1 or script_a == script_b:
        raise ValueError("Use positive epsilon/tail and distinct scripts")
    raw = Path(vocab_path).read_bytes()
    vocab = json.loads(raw)
    if not isinstance(vocab, list) or any(not isinstance(t, str) for t in vocab):
        raise ValueError("Expected a vocabulary-only JSON list of token strings")
    joint_vocab = set(vocab) - {"[UNK]"}
    assignments = Counter(classify_token(t, script_a, script_b) for t in joint_vocab)
    result = {
        "vocab_sha256": hashlib.sha256(raw).hexdigest(), "vocab_tokens": len(joint_vocab),
        "scripts": {"A": script_a, "B": script_b}, "assignments": dict(assignments),
        "epsilon": epsilon, "tail": tail, "tokenizers_version": tokenizers.__version__,
        "alpha_definition": "A fraction of UTF-8 bytes", "languages": {},
    }
    plans = candidate_plans(joint_vocab, {"A": corpus_a, "B": corpus_b},
                            lambda token: classify_token(token, script_a, script_b),
                            assignments, cache, epsilon, tail)
    # Finish vocabulary-based selection for BOTH languages before frequencies.
    frequencies = {}
    for language, (mono, files, merges, candidates, profile, diagnostics) in plans.items():
        observed = selected_frequencies(mono, files, merges, candidates, profile["bytes"])
        frequencies[language + "_in"] = [r["frequency"] for r in observed if r["included"]]
        frequencies[language + "_out"] = [r["frequency"] for r in observed if not r["included"]]
        result["languages"][language] = dict(profile, diagnostics=diagnostics, candidates=observed)
    result["solution"] = solve_constraints(
        frequencies["A_in"], frequencies["A_out"], frequencies["B_in"], frequencies["B_out"],
        objective=objective)
    return result


def solve_multilingual_constraints(frequencies):
    """Fit a simplex mixture with pairwise included/excluded tail comparisons.

    For every i != j, alpha_i*f_i(in) + s >= alpha_j*f_j(out).
    Linear slacks use original frequency units; squared hinges divide each
    comparison by f_i(in)+f_j(out), matching the binary objective.
    """
    import warnings
    import numpy as np
    from scipy import sparse
    from scipy.optimize import linprog, minimize, OptimizeWarning

    languages = list(frequencies)
    k = len(languages)
    if k < 2:
        raise ValueError("At least two languages are required")
    for sides in frequencies.values():
        if any(not math.isfinite(x) or x < 0 for side in ['in', 'out'] for x in sides[side]):
            raise ValueError("Frequencies must be finite and nonnegative")
    missing = [lang for lang, sides in frequencies.items() if not sides['in'] or not sides['out']]
    empty = {name: {'status': 'insufficient_evidence', 'estimate': None,
                    'objective': name, 'missing_candidate_languages': missing}
             for name in ['linear_slack', 'squared_hinge']}
    if missing:
        return empty
    rows, sums, pair_counts = [], [], {}
    for i, language_i in enumerate(languages):
        for j, language_j in enumerate(languages):
            if i == j:
                continue
            count = 0
            for a in frequencies[language_i]['in']:
                for b in frequencies[language_j]['out']:
                    if a + b <= 0:
                        continue
                    row = [0.] * k
                    row[i], row[j] = -a, b
                    rows.append(row)
                    sums.append(a + b)
                    count += 1
            pair_counts[language_i + '_in:' + language_j + '_out'] = count
    if not rows:
        return empty
    # Many tail candidates have identical frequencies. One slack for each
    # distinct coefficient row with its multiplicity as objective weight is
    # exactly equivalent to separate slacks for all duplicate comparisons.
    g, multiplicity = np.unique(np.asarray(rows), axis=0, return_counts=True)
    normalized = g / np.abs(g).sum(axis=1)[:, None]
    m, unique = len(rows), len(g)
    scale = float(np.max(np.abs(g)))
    equality = np.ones((1, k))

    def lp(cost, **kwargs):
        # SciPy forwards these HiGHS options with a wrapper warning. Limit
        # solver threads explicitly instead of relying on node-wide defaults.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected:.*', category=OptimizeWarning)
            return linprog(cost, method='highs-ds', options={
                'threads': 1, 'parallel': False, 'time_limit': 60.,
                'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}, **kwargs)

    strict = lp(np.zeros(k), A_ub=normalized, b_ub=np.zeros(unique),
                A_eq=equality, b_eq=[1.], bounds=[(0., 1.)] * k)
    if strict.status not in (0, 2):
        raise RuntimeError('Strict feasibility LP failed: ' + strict.message)
    status = 'feasible' if strict.success else 'conflicting'
    matrix = sparse.hstack([sparse.csr_matrix(g / scale), -sparse.eye(unique)], format='csr')
    costs = np.r_[np.zeros(k), multiplicity.astype(float)]
    eq = sparse.csr_matrix(np.r_[np.ones(k), np.zeros(unique)][None, :])
    bounds = [(0., 1.)] * k + [(0., None)] * unique
    fitted = lp(costs, A_ub=matrix, b_ub=np.zeros(unique), A_eq=eq, b_eq=[1.], bounds=bounds)
    if not fitted.success:
        raise RuntimeError('Linear slack LP failed: ' + fitted.message)
    face_tolerance = 0. if strict.success else max(1e-8, abs(fitted.fun) * 1e-9)
    face_matrix = sparse.vstack([matrix, sparse.csr_matrix(costs[None, :])], format='csr')
    face_rhs = np.r_[np.zeros(unique), fitted.fun + face_tolerance]
    extremes, ranges = [], {}
    for i, lang in enumerate(languages):
        endpoints = []
        for direction in [1., -1.]:
            cost = np.zeros(k + unique)
            cost[i] = direction
            endpoint = lp(cost, A_ub=face_matrix, b_ub=face_rhs,
                          A_eq=eq, b_eq=[1.], bounds=bounds)
            if not endpoint.success:
                raise RuntimeError('Optimal-mixture range LP failed: ' + endpoint.message)
            extremes.append(endpoint.x[:k])
            endpoints.append(float(endpoint.x[i]))
        ranges[lang] = {'lower': endpoints[0], 'upper': endpoints[1]}
    # A mean of feasible optimal mixtures is feasible and optimal. Coordinate
    # range midpoints alone would not necessarily sum to one or satisfy the LP.
    linear_alpha = np.mean(extremes, axis=0)
    linear_alpha = np.maximum(linear_alpha, 0.)
    linear_alpha /= linear_alpha.sum()

    def squared_loss(alpha):
        residual = np.maximum(0., normalized @ alpha)
        weighted = multiplicity * residual
        return float(weighted @ residual / m), 2 * normalized.T @ weighted / m

    squared = minimize(squared_loss, np.full(k, 1/k), method='SLSQP', jac=True,
                       bounds=[(0., 1.)] * k,
                       constraints={'type': 'eq', 'fun': lambda x: x.sum() - 1.,
                                    'jac': lambda x: np.ones(k)},
                       options={'ftol': 1e-14, 'maxiter': 2000})
    if not squared.success or abs(squared.x.sum() - 1) > 1e-8:
        raise RuntimeError('Squared hinge optimization failed: ' + squared.message)
    results = {}
    squared_alpha = linear_alpha if strict.success else squared.x
    for name, alpha in [('linear_slack', linear_alpha), ('squared_hinge', squared_alpha)]:
        slacks = np.maximum(0., g @ alpha)
        results[name] = {'objective': name, 'status': status,
            'estimate': dict(zip(languages, map(float, alpha))),
            'constraints': m, 'unique_frequency_constraints': unique, 'pairwise_constraint_counts': pair_counts,
            'violated_constraints': int(multiplicity @ (normalized @ alpha > 1e-9)),
            'total_linear_slack': float(multiplicity @ slacks), 'mean_linear_slack': float(multiplicity @ slacks / m),
            'mean_squared_hinge': squared_loss(alpha)[0],
            'strict_feasible': bool(strict.success)}
    results['linear_slack'].update({'solver': 'scipy.optimize.linprog/highs-ds; one thread',
        'slack_sharing': 'one nonnegative slack per comparison', 'slack_units': 'pair occurrences per UTF-8 byte',
        'optimal_alpha_ranges': ranges,
        'optimal_face_slack_tolerance': face_tolerance * scale,
        'minimum_total_linear_slack': float(fitted.fun * scale),
        'tie_break': 'mean of coordinate-extremizing optimal mixtures (within reported tolerance)'})
    results['squared_hinge'].update({'solver': 'scipy.optimize.minimize/SLSQP; analytic gradient',
                                   'iterations': int(squared.nit)})
    return results


def estimate_multilingual(vocab_path, corpora, scripts, *, cache, epsilon=1024, tail=32, reference_models=None):
    if (epsilon < 1 or tail < 1 or len(corpora) < 2 or set(corpora) != set(scripts)
            or len(set(scripts.values())) != len(scripts)):
        raise ValueError('Require matching language/script maps, distinct scripts, and positive epsilon/tail')
    raw = Path(vocab_path).read_bytes()
    vocab = json.loads(raw)
    if not isinstance(vocab, list) or any(not isinstance(t, str) for t in vocab):
        raise ValueError('Expected a vocabulary-only JSON list of token strings')
    joint_vocab = set(vocab) - {'[UNK]'}
    classifier = lambda token: classify_token_scripts(token, scripts)
    assignments = Counter(classifier(t) for t in joint_vocab)
    plans = candidate_plans(joint_vocab, corpora, classifier, assignments, cache, epsilon, tail, reference_models)
    result = {'vocab_sha256': hashlib.sha256(raw).hexdigest(), 'vocab_tokens': len(joint_vocab),
              'scripts': scripts, 'assignments': dict(assignments), 'epsilon': epsilon, 'tail': tail,
              'tokenizers_version': tokenizers.__version__, 'alpha_definition': 'fractions of UTF-8 bytes',
              'languages': {}}
    frequencies = {}
    # All vocabulary-only candidate plans are finished before measuring frequency.
    for lang, (mono, files, merges, candidates, profile, diagnostics) in plans.items():
        observed = selected_frequencies(mono, files, merges, candidates, profile['bytes'])
        frequencies[lang] = {side: [r['frequency'] for r in observed if r['included'] == included]
                             for side, included in [('in', True), ('out', False)]}
        result['languages'][lang] = dict(profile, diagnostics=diagnostics, candidates=observed)
    result['solutions'] = solve_multilingual_constraints(frequencies)
    return result


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def evaluate(runs, reference, output, *, language_a="en", language_b="ru",
             epsilon=1024, tail=32, seed=0, max_trials=5, objective="squared_hinge"):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    vocabs = sorted(Path(runs).glob(f"alpha_*/seed_{seed}/vocab_only.json"))[:max_trials]
    if not vocabs:
        raise ValueError("No matching joint vocabulary exports")
    rows = []
    for i, vocab in enumerate(vocabs):
        prediction = estimate(vocab, Path(reference) / language_a, Path(reference) / language_b,
                              cache=output / ".mono_cache", epsilon=epsilon, tail=tail,
                              objective=objective)
        prediction_path = output / f"prediction_{i:03d}.json"
        save_json(prediction_path, prediction)
        # Ground truth is read only after inference and prediction persistence.
        truth = json.loads((vocab.parent / "meta.json").read_text())
        if set(truth["byte_count"]) != {language_a, language_b}:
            raise ValueError("Evaluation requires exactly the two specified languages")
        actual_alpha = truth["byte_count"][language_a] / sum(truth["byte_count"].values())
        solution = prediction["solution"]
        inferred = solution["estimate"]
        row = {"trial": str(vocab.parent), "prediction": str(prediction_path),
               "alpha_actual": actual_alpha, "alpha_estimated": inferred,
               "absolute_error": None if inferred is None else abs(inferred - actual_alpha),
               "status": solution["status"], "strict_lower": solution["strict_lower"],
               "strict_upper": solution["strict_upper"],
               "strict_covers_truth": (None if solution["status"] == "insufficient_evidence" else
                                       solution["strict_lower"] <= actual_alpha <= solution["strict_upper"]),
               "candidates": {lang: {side: prediction["languages"][lang]["diagnostics"][side + "_candidates"]
                                     for side in ["included", "excluded"]} for lang in ["A", "B"]}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    errors = [r["absolute_error"] for r in rows if r["absolute_error"] is not None]
    coverage = [r["strict_covers_truth"] for r in rows if r["strict_covers_truth"] is not None]
    summary = {"reference": str(reference), "language_a": language_a, "language_b": language_b,
               "epsilon": epsilon, "tail": tail, "seed": seed, "trials": rows, "objective": objective,
               "scored_trials": len(errors),
               "mean_absolute_error": sum(errors) / len(errors) if errors else None,
               "root_mean_squared_error": math.sqrt(sum(x*x for x in errors) / len(errors)) if errors else None,
               "coverage_scored_trials": len(coverage),
               "strict_coverage": sum(coverage) / len(coverage) if coverage else None,
               "status_counts": dict(Counter(r["status"] for r in rows))}
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("estimate")
    single.add_argument("--vocab", type=Path, required=True)
    single.add_argument("--corpus-a", type=Path, required=True)
    single.add_argument("--corpus-b", type=Path, required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--cache", type=Path, required=True)
    single.add_argument("--script-a", default="LATIN")
    single.add_argument("--script-b", default="CYRILLIC")
    batch = commands.add_parser("evaluate")
    batch.add_argument("--runs", type=Path, required=True)
    batch.add_argument("--reference", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--language-a", default="en")
    batch.add_argument("--language-b", default="ru")
    batch.add_argument("--seed", type=int, default=0)
    batch.add_argument("--max-trials", type=int, default=5)
    multi = commands.add_parser('estimate-multilingual')
    multi.add_argument('--vocab', type=Path, required=True)
    multi.add_argument('--reference', type=Path, required=True)
    multi.add_argument('--languages', required=True, help='Comma-separated reference subdirectories')
    multi.add_argument('--scripts', required=True, help='Matching Unicode name prefixes, e.g. LATIN,CYRILLIC,GREEK')
    multi.add_argument('--output', type=Path, required=True)
    multi.add_argument('--cache', type=Path, required=True)
    for subparser in [single, batch, multi]:
        subparser.add_argument("--epsilon", type=int, default=1024)
        subparser.add_argument("--tail", type=int, default=32)
    for subparser in [single, batch]:
        subparser.add_argument("--objective", choices=["squared_hinge", "linear_slack"],
                               default="squared_hinge")
    args = parser.parse_args()
    try:
        if args.command == 'estimate-multilingual':
            if args.output.exists():
                raise ValueError(f'Refusing to overwrite {args.output}')
            languages, scripts = args.languages.split(','), args.scripts.split(',')
            if len(languages) != len(scripts) or len(set(languages)) != len(languages):
                raise ValueError('Require equally many distinct languages and scripts')
            result = estimate_multilingual(args.vocab,
                {lang: args.reference / lang for lang in languages}, dict(zip(languages, scripts)),
                cache=args.cache, epsilon=args.epsilon, tail=args.tail)
            save_json(args.output, result)
            print(json.dumps(result['solutions']))
            return
        if args.command == "estimate":
            if args.output.exists():
                raise ValueError(f"Refusing to overwrite {args.output}")
            result = estimate(args.vocab, args.corpus_a, args.corpus_b, cache=args.cache,
                              epsilon=args.epsilon, tail=args.tail,
                              script_a=args.script_a, script_b=args.script_b, objective=args.objective)
            save_json(args.output, result)
            print(json.dumps({k: v for k, v in result["solution"].items()
                              if not k.endswith("_thresholds")}))
        else:
            if args.max_trials < 1:
                raise ValueError("max-trials must be positive")
            evaluate(args.runs, args.reference, args.output, language_a=args.language_a,
                     language_b=args.language_b, epsilon=args.epsilon, tail=args.tail,
                     seed=args.seed, max_trials=args.max_trials, objective=args.objective)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
