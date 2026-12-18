"""The 44-byte garden, sailing and weather experiment.

The target BPE defines the observed vocabulary. Only fit_lp1 uses the hidden
order for recovery. Each pseudo trainer receives the labeled panels and the
unordered set of observed spellings. run returns only post-update iterates.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import gcd, lcm
from multiprocessing import get_context
from operator import index
from random import Random

import numpy as np

from . import METHODS
from ._synthetic_fit import Trainer

NAMES = ("Garden notes", "Sailing notes", "Weather notes")
SIZES = (500, 300, 200)
COPIES = (6, 10, 15)
PSEUDO_COUNT = 900
CLAUSES = (
    (  # Garden
        "seed pods grow",
        "seed pods open",
        "seed beds grow",
        "seed beds form",
        "soil lets root",
        "soil gets rain",
        "soil beds rest",
        "leaf buds open",
        "leaf tips curl",
        "root tips grow",
        "buds open wide",
        "bees seek buds",
        "bees seek food",
        "moss hugs bark",
        "rain wets soil",
        "fern tips curl",
        "root digs deep",
        "vines run wild",
        "soil gets damp",
        "seed rows thin",
    ),
    (  # Sailing
        "crew trim sail",
        "crew haul sail",
        "crew furl sail",
        "crew reef sail",
        "wind hits sail",
        "wind hits mast",
        "mast hits dock",
        "boat tips port",
        "boat hits dock",
        "keel hits sand",
        "crew coil rope",
        "crew stow gear",
        "crew mend sail",
        "crew tack west",
        "wind fills jib",
        "sail gets taut",
        "keel cuts surf",
        "hull cuts surf",
        "rain wets deck",
        "boat goes east",
    ),
    (  # Weather
        "rain hits roof",
        "rain hits road",
        "rain hits town",
        "rain wets soil",
        "wind hits roof",
        "wind hits town",
        "gust hits roof",
        "snow hits road",
        "snow caps rock",
        "mist dims view",
        "rain hits soil",
        "rain gets cold",
        "gale hits town",
        "rain hits deck",
        "mist dims road",
        "hail hits roof",
        "snow gets deep",
        "gale hits port",
        "wind gets cold",
        "rain gets hard",
    ),
)


def _notes(clauses, size, rng):
    """Each 20-note block uses every clause once in each of three positions."""
    clauses = list(clauses)
    rng.shuffle(clauses)
    width = len(clauses)
    # Keep the original generator's random draws for 300 unused companion
    # notes so that later sources also match the original targets exactly.
    shifts = list(permutations(range(1, width), 2))
    selected = rng.sample(shifts, (size + 300) // width)
    result = [
        " ".join((clauses[i], clauses[(i + d) % width], clauses[(i + e) % width]))
        for d, e in selected[: size // width]
        for i in range(width)
    ]
    rng.shuffle(result)
    rng.shuffle(list(range(300)))
    return result


def generate(merges=24):
    """Create 1,000 distinct notes, balanced reference panels and a target BPE."""
    merges = index(merges)
    if merges < 1:
        raise ValueError("merges must be positive")
    rng = Random(61997)
    target = [_notes(clauses, n, rng) for clauses, n in zip(CLAUSES, SIZES)]
    reference = [notes * repeats for notes, repeats in zip(target, COPIES)]
    counts = Counter(word for notes in target for note in notes for word in note.split())
    alphabet = sorted(set("".join(counts)))
    trainer = Trainer(reference, alphabet)
    weights = np.asarray([counts[word] for word in trainer.words], dtype=np.int32)
    order = [trainer.pairs[j] for j in trainer.train_counts(weights, merges)]
    observed = set(alphabet) | {left + right for left, right in order}
    return dict(
        names=NAMES,
        target=target,
        reference=reference,
        truth=np.array(SIZES) / sum(SIZES),
        alphabet=alphabet,
        order=order,
        observed=observed,
    )


# A mixture is represented by three integer numerators and a common denominator.
# Exact arithmetic keeps ties in the 900-document allocation reproducible.
def _shares(state):
    nums, den = state
    return np.array([n / den for n in nums])


def _initial(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    units = 1_000_000
    quota = rng.dirichlet(np.ones(3)) * units
    counts = np.floor(quota).astype(int)
    order = np.argsort(-(quota - counts), kind="stable")
    counts[order[: units - int(counts.sum())]] += 1
    if min(counts) <= 0:
        raise ValueError(f"Seed {seed} produced a boundary start after rounding")
    return tuple(map(int, counts)), units


def _allocate(state):
    """Round to 900 notes by largest remainder, breaking ties in source order."""
    nums, den = state
    base, remainder = zip(*(divmod(PSEUDO_COUNT * n, den) for n in nums))
    counts = list(base)
    priority = sorted(range(3), key=lambda i: -remainder[i])
    for i in priority[: PSEUDO_COUNT - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def _vertex(values):
    """Recover simple rational LP vertices within the experiment's tolerance."""
    fractions = []
    for value in values:
        x = Fraction(str(value))
        candidate = x.limit_denominator(1_000_000)
        fractions.append(candidate if abs(candidate - x) <= Fraction(1, 10**12) else x)
    if min(fractions) < 0 or abs(sum(fractions) - 1) > Fraction(1, 10**9):
        raise ValueError("LP returned an invalid mixture")
    common = lcm(*(x.denominator for x in fractions))
    numerators = tuple(int(x * common) for x in fractions)
    divisor = gcd(*numerators)
    return tuple(n // divisor for n in numerators), sum(numerators) // divisor


def _update(prior, proposal, eta):
    """Compute (1 - eta) * prior + eta * proposal with a common denominator."""
    if eta == 1:
        return proposal
    nums, den = prior
    new_nums, new_den = proposal
    common = gcd(den, new_den)
    a = (new_den // common) * (eta.denominator - eta.numerator)
    b = (den // common) * eta.numerator
    updated = tuple(a * x + b * y for x, y in zip(nums, new_nums))
    return updated, den * (new_den // common) * eta.denominator


def fit_lp1(data):
    """Estimate the mixture once using the ordered target merges."""
    trainer = Trainer(data["reference"], data["observed"])
    ranks = tuple(trainer.pair_index[tuple(pair)] for pair in data["order"])
    estimate, _, _, _ = trainer.fit("LP1", ranks)
    return _shares(_vertex(estimate))


def first_round(data, seed=7301):
    """Inspect the common pseudo draw, each replay and the raw LP proposals."""
    seed = index(seed)
    start = _initial(seed)
    allocation = _allocate(start)
    trainer = Trainer(data["reference"], data["observed"])
    budget = len(trainer.observed) - len(trainer.alphabet)
    sampled = trainer.sampled_prefixes(Random(seed), PSEUDO_COUNT)
    native = trainer.train(sampled, allocation, budget)
    result = dict(
        start=_shares(start), allocation=allocation, native=[trainer.pairs[i] for i in native]
    )
    for method in METHODS:
        order = trainer.replay_order(method, native)
        estimate, slack, rows, reversals = trainer.fit(method, order)
        result[method] = dict(
            order=[trainer.pairs[i] for i in order],
            estimate=_shares(_vertex(estimate)),
            slack=slack,
            rows=rows,
            reversals=reversals,
        )
    return result


def _run_seed(job):
    panels, observed, seed, etas, steps, merges = job
    trainer = Trainer(panels, observed)

    @lru_cache(maxsize=None)
    def proposal(order, reverse):
        # After ordering, V1 and V2 differ only when their replay lists differ.
        raw, _, _, _ = trainer.fit("V1" if reverse else "V0", order)
        return _vertex(raw)

    start = _initial(seed)
    rng = Random(seed)
    paths = np.empty((len(etas), len(METHODS), steps, 3))
    states = {idx: start for idx in np.ndindex(paths.shape[:2])}
    for t in range(steps):
        # Match the random indices across all methods and learning rates.
        sampled = trainer.sampled_prefixes(rng, PSEUDO_COUNT)
        native_orders = {}
        for (e, m), current in states.items():
            counts = _allocate(current)
            if counts not in native_orders:
                native_orders[counts] = trainer.train(sampled, counts, merges)
            method = METHODS[m]
            order = trainer.replay_order(method, native_orders[counts])
            updated = _update(current, proposal(order, method != "V0"), etas[e])
            states[e, m] = updated
            paths[e, m, t] = _shares(updated)
    return paths


def run(
    data, *, etas=(0.001, 0.01, 1.0), steps=2000, seeds=tuple(range(7301, 7311)), merges=24, workers=1
):
    """Refit LP1 and all V0–V2 trajectories.

    paths has axes (eta, method, seed, update, source). Its first update is
    alpha_1. starts has axes (seed, source). No fit reads a saved trajectory.
    """
    steps, merges, workers = map(index, (steps, merges, workers))
    seeds = tuple(map(index, seeds))
    etas = tuple(Fraction(str(eta)) for eta in etas)
    if min(steps, merges, workers) <= 0 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use positive steps, merges and workers, and distinct seeds")
    if not etas or any(not 0 < eta <= 1 for eta in etas):
        raise ValueError("Specify learning rates in (0, 1]")
    if merges != len(data["observed"]) - len(data["alphabet"]):
        raise ValueError("Call generate(merges=...) with the same budget as run()")
    starts = np.stack([_shares(_initial(seed)) for seed in seeds])
    jobs = [(data["reference"], data["observed"], seed, etas, steps, merges) for seed in seeds]
    if workers == 1 or len(jobs) == 1:
        paths = np.stack([_run_seed(job) for job in jobs], axis=2)
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")
        ) as pool:
            paths = np.stack(list(pool.map(_run_seed, jobs)), axis=2)
    return dict(
        paths=paths,
        starts=starts,
        lp1=fit_lp1(data),
        etas=np.asarray(etas, dtype=float),
        seeds=np.asarray(seeds),
    )


def _count_tables(data, order):
    """Expose the reference counts immediately before each scheduled merge."""
    trainer = Trainer(data["reference"], data["observed"])
    state = trainer.initial
    for winner in order:
        ids, _, source, removals = trainer.table(state)
        yield {trainer.pairs[j]: counts for j, counts in zip(ids, source)}
        state ^= removals.get(trainer.pair_index[winner], 0)


def first_change(data, first):
    """Show two competing rules at the first rank where reordering matters."""
    observed = data["observed"]
    native = first["native"]
    promoted = first["V0"]["order"]
    for rank, (p, q, counts) in enumerate(zip(native, promoted, _count_tables(data, native)), 1):
        if p != q:
            return [
                dict(
                    pair=pair,
                    native=native.index(pair) + 1,
                    replay=promoted.index(pair) + 1,
                    observed="".join(pair) in observed,
                    counts=counts.get(pair, np.zeros(3, dtype=int)),
                )
                for pair in (p, q)
            ]
    return []


def zero_slack_bounds(data):
    """Coordinate extrema of the LP1 solution set for exact copied references."""
    from scipy.optimize import linprog

    order = data["order"]
    rows = [
        count - counts[winner]
        for winner, counts in zip(order, _count_tables(data, order))
        for rival, count in counts.items()
        if rival != winner
    ]

    # The correct data proportions witness a zero-slack optimum. This property
    # need not hold with independently sampled references.
    def extreme(direction, k):
        fit = linprog(
            direction * np.eye(3)[k],
            A_ub=np.asarray(rows),
            b_ub=np.zeros(len(rows)),
            A_eq=np.ones((1, 3)),
            b_eq=[1.0],
            method="highs",
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[k]

    return np.array([[extreme(1, k), extreme(-1, k)] for k in range(3)])
