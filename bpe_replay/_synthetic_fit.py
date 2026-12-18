"""Cache word boundaries and adjacency counts on the small synthetic lexicon."""

from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .ordering import v0_rule_indices


class Trainer:
    """Reuse reference counts for BPE states with identical within-word boundaries."""

    def __init__(self, panels, observed):
        words = sorted({word for panel in panels for doc in panel for word in doc.split()})
        self.words = words
        self.panel_length = len(panels[0])
        alphabet = set().union(*(set(word) for word in words))
        if alphabet != {tok for tok in observed if len(tok) == 1}:
            raise ValueError("Reference and observed alphabets differ")
        self.alphabet = alphabet
        self.observed = frozenset(observed)
        word_index = {word: i for i, word in enumerate(words)}
        self.document_counts = np.zeros((3, self.panel_length, len(words)), dtype=np.int32)
        for source, panel in enumerate(panels):
            for doc_index, doc in enumerate(panel):
                for word, count in Counter(doc.split()).items():
                    self.document_counts[source, doc_index, word_index[word]] = count
        self.reference = self.document_counts.sum(axis=1, dtype=np.int32).T.copy()
        self.denominator = sum(len(doc.encode("ascii")) for doc in panels[0])
        # Every pair reachable within a word is two contiguous nonempty substrings.
        self.pairs = sorted(
            {
                (w[a:b], w[b:c])
                for w in words
                for a in range(len(w))
                for b in range(a + 1, len(w))
                for c in range(b + 1, len(w) + 1)
            }
        )
        self.pair_index = {pair: i for i, pair in enumerate(self.pairs)}
        self.is_observed = np.array([a + b in observed for a, b in self.pairs])
        # One bit per original character boundary, packed across all words.
        # Removing a bit joins its neighboring tokens. Different rule histories
        # that end with the same retained boundaries share their entire table.
        self.offsets, self.masks = [], []
        offset = 0
        for w in words:
            self.offsets.append(offset)
            self.masks.append((1 << (len(w) - 1)) - 1)
            offset += len(w) - 1
        self.initial = (1 << offset) - 1
        self.word_parts = lru_cache(maxsize=None)(self._word_parts)
        self.table = lru_cache(maxsize=1800)(self._table)

    def sampled_prefixes(self, rng, size):
        indices = rng.choices(range(self.panel_length), k=size)
        counts = self.document_counts[:, indices, :]
        prefix = np.zeros((3, size + 1, len(self.words)), dtype=np.int32)
        np.cumsum(counts, axis=1, out=prefix[:, 1:])
        return prefix

    def _word_parts(self, index, mask):
        w = self.words[index]
        cuts = [0] + [i for i in range(1, len(w)) if mask & (1 << (i - 1))] + [len(w)]
        counts, removals = {}, {}
        previous_right = {}
        for a, b, c in zip(cuts, cuts[1:], cuts[2:]):
            key = self.pair_index[w[a:b], w[b:c]]
            counts[key] = counts.get(key, 0) + 1
            # Count overlapping adjacencies above, but apply a chosen rule
            # only at nonoverlapping occurrences from left to right.
            if a >= previous_right.get(key, 0):
                removals[key] = removals.get(key, 0) | (1 << (self.offsets[index] + b - 1))
                previous_right[key] = c
        return [(key, n, removals[key]) for key, n in counts.items()]

    def _table(self, state):
        word_rows, rows_seen, removals = [], set(), {}
        for i, (mask, offset) in enumerate(zip(self.masks, self.offsets)):
            entries = self.word_parts(i, (state >> offset) & mask)
            for key, n, delete in entries:
                rows_seen.add(key)
                removals[key] = removals.get(key, 0) | delete
                word_rows.append((key, i, n))
        ids = np.array(sorted(rows_seen), dtype=np.int32)
        index = {key: j for j, key in enumerate(ids.tolist())}
        table = np.zeros((len(ids), len(self.words)), dtype=np.int32)
        for key, i, n in word_rows:
            table[index[key], i] = n
        return ids, table, table @ self.reference, removals

    def train(self, prefix, counts, budget):
        garden_stop, sailing_size, _ = counts
        sailing_stop = garden_stop + sailing_size
        weights = (
            prefix[0, garden_stop]
            + prefix[1, sailing_stop]
            - prefix[1, garden_stop]
            + prefix[2, -1]
            - prefix[2, sailing_stop]
        )
        return self.train_counts(weights, budget)

    def train_counts(self, weights, budget):
        """Greedy, lexicographic BPE on a vector of word counts."""
        state, order = self.initial, []
        for _ in range(budget):
            ids, table, _, removals = self.table(state)
            totals = table @ weights
            row = totals.argmax() if totals.size else None
            if row is None or not totals[row]:
                raise ValueError("Sample exhausted possible merges before target budget")
            winner = int(ids[row])
            order.append(winner)
            state ^= removals[winner]
        return tuple(order)

    def replay_order(self, method, native):
        if method in ("V0", "V1"):
            pairs = [self.pairs[i] for i in native]
            return tuple(native[i] for i in v0_rule_indices(pairs, self.observed, self.alphabet))
        if method == "V2":
            return native
        raise ValueError(f"Unknown method {method}")

    def fit(self, method, order):
        """Replay on all references and minimize shared rank and rival slacks."""
        if method not in ("LP1", "V0", "V1", "V2"):
            raise ValueError(f"Unknown method {method}")
        state = self.initial
        stages, competing_pairs, differences = [], [], []
        reversals = 0
        for r, winner in enumerate(order):
            ids, _, source, removals = self.table(state)
            keep = ids != winner
            # A promoted rule can be unavailable at its assumed rank.
            if winner in removals:
                winner_rates = source[ids.searchsorted(winner)]
                state ^= removals[winner]
            else:
                winner_rates = np.zeros(3, dtype=np.int32)
            rivals = ids[keep]
            delta = source[keep] - winner_rates
            if method in ("V1", "V2") and not self.is_observed[winner]:
                reverse = self.is_observed[rivals]
                delta[reverse] *= -1
                reversals += int(reverse.sum())
            stages.append(np.full(len(rivals), r, dtype=np.int32))
            competing_pairs.append(rivals)
            differences.append(delta)
        stages = np.concatenate(stages)
        rivals = np.concatenate(competing_pairs)
        delta = np.concatenate(differences) / self.denominator
        # Preserve the original LP column order for nonunique optima.
        keys, first = np.unique(rivals, return_index=True)
        columns = np.zeros(len(self.pairs), dtype=np.int32)
        columns[keys[np.argsort(first)]] = np.arange(len(keys))
        n = 3 + len(order) + len(keys)
        rows = len(rivals)
        cols = np.column_stack(
            (np.tile(np.arange(3), (rows, 1)), 3 + stages, 3 + len(order) + columns[rivals])
        )
        vals = np.column_stack((delta, -np.ones((rows, 2)))).ravel()
        A = coo_matrix((vals, (np.repeat(np.arange(rows), 5), cols.ravel())), shape=(rows, n)).tocsr()
        cost = np.r_[np.zeros(3), np.ones(n - 3)]
        simplex = np.zeros((1, n))
        simplex[0, :3] = 1
        fit = linprog(
            cost, A_ub=A, b_ub=np.zeros(rows), A_eq=simplex, b_eq=[1], bounds=(0, None), method="highs"
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[:3], float(fit.fun), rows, reversals
