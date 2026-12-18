"""Train a target byte-level BPE and recover its domain shares on matched draws."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz, vstack
from tokenizers.pre_tokenizers import ByteLevel

from . import METHODS
from .lp import solve
from .native import engine_type
from .ordering import replay_rules
from .redpajama import COPIES, SOURCES, WIDTH

ALPHABET = sorted(ByteLevel.alphabet())


def allocate(size, shares):
    """Allocate whole excerpts by largest remainder. Break exact ties by domain."""
    raw = size * np.asarray(shares, dtype=float)
    counts = np.floor(raw).astype(int)
    order = np.argsort(-np.round(raw - counts, 10), kind="stable")
    counts[order[: size - counts.sum()]] += 1
    return counts


def start(seed):
    draw = np.random.default_rng(np.random.SeedSequence([seed, 0])).dirichlet(np.ones(3))
    initial = allocate(1_000_000, draw) / 1_000_000
    if min(initial) <= 0:
        raise ValueError(f"Seed {seed} rounded to a boundary point")
    return initial


def _panel(root, name, split, size, ncols):
    matrix = load_npz(root / f"{name}_{split}.npz")[:size]
    if matrix.shape[0] != size or matrix.shape[1] > ncols:
        raise ValueError(f"Rebuild the sample cache for {name} {split}.")
    matrix.resize((size, ncols))
    return matrix


class Design:
    """One fixed target and three equally sized reference panels."""

    def __init__(self, samples, size, mode, merges):
        self.samples = Path(samples).resolve()
        manifest = json.loads((self.samples / "manifest.json").read_text())
        if size <= 0 or size > manifest["max_size"] or size % 10:
            raise ValueError("Size must be a positive multiple of ten within the prepared capacity.")
        if mode not in ("copies", "independent") or merges < 1:
            raise ValueError("Choose copies or independent and a positive merge budget.")
        self.size, self.mode, self.merges = size, mode, merges
        self.sample_seed = manifest["seed"]
        self.nref, self.pseudo_size = 3 * size, 9 * size // 10
        self.nbytes = self.nref * WIDTH
        words = json.loads((self.samples / "vocabulary.json").read_text())
        self.engine = engine_type()(ALPHABET, words)
        target, reference = [], []
        for name, copies in zip(SOURCES, COPIES):
            part = _panel(self.samples, name, "target", self.nref // copies, len(words))
            target.append(part)
            if mode == "copies":
                reference.append(vstack([part] * copies, format="csr"))
            else:
                reference.append(_panel(self.samples, name, "reference", self.nref, len(words)))
        self.truth = np.array([m.shape[0] / size for m in target])
        self.draws = vstack(reference, format="csr").T.tocsr()

        def aggregate(parts):
            return np.column_stack([np.asarray(m.sum(axis=0)).ravel() for m in parts]).astype("i")

        target_counts, self.ref = aggregate(target), aggregate(reference)
        lengths = np.fromiter(map(len, words), dtype=np.int64)
        np.testing.assert_array_equal(lengths @ target_counts, size * WIDTH * self.truth)
        np.testing.assert_array_equal(lengths @ self.ref, [self.nbytes] * 3)
        if mode == "copies":
            np.testing.assert_array_equal(self.ref, target_counts * COPIES)

        # Only the LP1 benchmark gets the true merge list.
        self.order = self.engine.train(target_counts, merges)
        self.observed = set(ALPHABET) | {a + b for a, b in self.order}
        if len(self.observed) != len(ALPHABET) + merges:
            raise ValueError("Duplicate merge products in the target vocabulary")

    def sample(self, alpha, rng):
        counts = allocate(self.pseudo_size, alpha)
        indices = rng.integers(0, self.nref, self.pseudo_size)
        indices[counts[0] :] += self.nref
        indices[counts[0] + counts[1] :] += self.nref
        weights = np.bincount(indices, minlength=3 * self.nref).astype("i")
        sample = np.zeros_like(self.ref)
        sample[:, 0] = self.draws @ weights
        return sample, counts

    def fit(self, order, method, *, bounds=False):
        if method not in ("LP1", *METHODS):
            raise ValueError(method)
        reverse = method in ("V1", "V2")
        rows, total, flipped, absent = self.engine.compare(self.ref, order, self.observed, reverse)
        estimate, slack, intervals = solve(rows, len(order), bounds)
        return dict(
            estimate=estimate,
            objective=slack / self.nbytes,
            bounds=intervals,
            comparisons=total,
            reversals=flipped,
            absent_ranks=absent,
        )

    def iteration(self, alpha, rng, method):
        sample, allocation = self.sample(alpha, rng)
        native = self.engine.train(sample, self.merges)
        order, ranks = replay_rules(method, native, self.observed, ALPHABET)
        fit = self.fit(order, method)
        return dict(**fit, order=order, ranks=ranks, native=native, allocation=allocation)


def _trajectory(design, seed, method, steps, eta):
    # The same index stream is used for the three methods at a given seed.
    alpha, rng = start(seed), np.random.default_rng(seed)
    path, seconds = np.empty((steps, 3)), np.empty(steps)
    for t in range(steps):
        t0 = perf_counter()
        fit = design.iteration(alpha, rng, method)
        alpha = (1 - eta) * alpha + eta * fit["estimate"]
        path[t] = alpha
        seconds[t] = perf_counter() - t0
    return path, seconds


def _init_worker(*args):
    global _WORKER_DESIGN
    _WORKER_DESIGN = Design(*args)


def _worker(job):
    return _trajectory(_WORKER_DESIGN, *job)


def run(design, *, steps, seeds, eta=1.0, workers=1):
    """One known-order fit and a fresh trajectory for each method and starting seed."""
    if not 0 < eta <= 1 or not seeds or min(steps, workers) < 1:
        raise ValueError("Choose 0 < eta <= 1 and positive steps, seed count and workers.")
    t0 = perf_counter()
    lp1 = design.fit(design.order, "LP1")["estimate"]
    lp1_seconds = perf_counter() - t0
    jobs = [(seed, m, steps, eta) for seed in seeds for m in METHODS]
    if workers == 1:
        fits = [_trajectory(design, *job) for job in jobs]
    else:
        init = (design.samples, design.size, design.mode, design.merges)
        with ProcessPoolExecutor(
            max_workers=min(len(jobs), workers),
            mp_context=get_context("spawn"),
            initializer=_init_worker,
            initargs=init,
        ) as pool:
            fits = list(pool.map(_worker, jobs))

    def stack(k):
        values = np.stack([fit[k] for fit in fits])
        return values.reshape((len(seeds), len(METHODS), *values.shape[1:])).swapaxes(0, 1)

    return dict(
        paths=stack(0),
        seconds=stack(1),
        starts=np.array([start(seed) for seed in seeds]),
        seeds=np.array(seeds),
        lp1=lp1,
        lp1_seconds=lp1_seconds,
        true_order=np.array(design.order),
        size=design.size,
        mode=design.mode,
        merges=design.merges,
        eta=eta,
        sample_seed=design.sample_seed,
    )
