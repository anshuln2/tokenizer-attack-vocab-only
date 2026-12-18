"""Exact LP1 separation. Add violated inequalities until the relaxation optimum is feasible."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def solve(rows, ranks, bounds=False):
    n = len(rows)
    rivals = int(rows[:, 1].max()) + 1 if n else 0
    variables = 3 + ranks + rivals
    rank_cols = 3 + rows[:, 0]
    pair_cols = 3 + ranks + rows[:, 1]
    delta = np.ascontiguousarray(rows[:, 2:], dtype=float)
    cost = np.ones(variables)
    cost[:3] = 0
    simplex = 1 - cost
    # For the initial restricted LP keep the largest differences at the
    # barycenter. A new candidate is always tested against the complete LP.
    chosen = np.zeros(n, dtype=bool)
    if n:
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(rows[:, 0])), n]
        scores = delta.sum(axis=1)
        for start, end in zip(starts[:-1], starts[1:]):
            k = min(6, end - start)
            indices = start + np.argpartition(scores[start:end], -k)[-k:]
            chosen[indices] = True

    def optimize(c, eq, rhs):
        while True:
            idx = np.flatnonzero(chosen)
            columns = np.empty((len(idx), 5), dtype="i")
            columns[:, :3] = [0, 1, 2]
            columns[:, 3] = rank_cols[idx]
            columns[:, 4] = pair_cols[idx]
            values = np.full((len(idx), 5), -1.0, dtype=float)
            values[:, :3] = delta[idx]
            A = csr_matrix(
                (values.ravel(), columns.ravel(), np.arange(0, len(idx) * 5 + 1, 5)),
                shape=(len(idx), variables),
            )
            lp = linprog(
                c,
                A_ub=A,
                b_ub=np.zeros(len(idx)),
                A_eq=np.atleast_2d(eq),
                b_eq=rhs,
                method="highs",
                options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8},
            )
            if not lp.success:
                raise RuntimeError(lp.message)
            violation = delta @ lp.x[:3] - lp.x[rank_cols] - lp.x[pair_cols]
            bad = violation > 1e-7
            if not bad.any():
                return lp
            if chosen[bad].all():
                raise ArithmeticError("LP solution violates an active inequality")
            # Add the strongest violations per rank to avoid large early batches.
            if bad.sum() <= 1200:
                chosen[bad] = True
            else:
                for start, end in zip(starts[:-1], starts[1:]):
                    part = violation[start:end]
                    k = min(8, len(part))
                    indices = np.argpartition(part, -k)[-k:]
                    chosen[start + indices[part[indices] > 1e-7]] = True

    fit = optimize(cost, simplex, [1.0])
    x = np.maximum(0, fit.x[:3])
    x /= x.sum()
    intervals = None
    if bounds:
        intervals = []
        for k in range(3):
            unit = np.zeros(variables)
            unit[k] = 1
            intervals.append(
                [float(optimize(sign * unit, [simplex, cost], [1.0, fit.fun]).x[k]) for sign in (1, -1)]
            )
    return x, float(fit.fun), intervals
