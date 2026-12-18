"""Priority scheduling shared by the synthetic and real experiments."""

from collections import defaultdict, deque
from heapq import heappop, heappush


def _fully_observed(pair, observed):
    left, right = pair
    return left in observed and right in observed and left + right in observed


def v0_prefix_length(replay, observed):
    """Return the boundary between the emitted observed-only prefix and the repaired suffix."""
    return next(
        (i for i, pair in enumerate(replay) if not _fully_observed(pair, observed)), len(replay)
    )


def v0_rule_indices(order, observed_vocabulary, alphabet):
    """Put the observed-only closure first, then insert blocked rules at their earliest legal gap.

    Rules touching an unobserved token keep their native order. At each gap use
    native rank to break ties between ready fully observed rules, including any
    that a newly emitted rule unlocks.
    """
    available = set(alphabet)
    deferred = deque()
    ready = []  # Heap of fully observed rule indices, ordered by native rank.
    waiting = defaultdict(list)
    missing_count = [0] * len(order)
    for index, pair in enumerate(order):
        if not _fully_observed(pair, observed_vocabulary):
            deferred.append(index)
            continue
        left, right = pair
        missing = {left, right} - available
        missing_count[index] = len(missing)
        if not missing:
            ready.append(index)  # Native-order indices already satisfy the heap property.
        for token in missing:
            waiting[token].append(index)

    indices = []
    while len(indices) < len(order):
        if ready:
            index = heappop(ready)
        elif deferred:
            index = deferred.popleft()
        else:
            raise ValueError(f"No ready V0 merge; missing input tokens {sorted(waiting)}")
        left, right = order[index]
        if left not in available or right not in available:
            raise ValueError(f"No ready V0 merge at native rank {index + 1}: {(left, right)}")
        indices.append(index)
        product = left + right
        if product not in available:
            available.add(product)
            for dependent in waiting.pop(product, ()):
                missing_count[dependent] -= 1
                if missing_count[dependent] == 0:
                    heappush(ready, dependent)
    return indices


def replay_rules(method, order, observed, alphabet):
    """Return scheduled pairs and one-based native ranks, retaining all rules."""
    if method in ("V0", "V1"):
        indices = v0_rule_indices(order, observed, alphabet)
    elif method == "V2":
        indices = range(len(order))
    else:
        raise ValueError(f"Unsupported method {method!r}")
    return [tuple(order[i]) for i in indices], [i + 1 for i in indices]
