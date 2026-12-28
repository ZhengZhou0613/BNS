"""Reproduce Example 4 and Table S1 in Supplement Section 2.3 (seven dropout shapes).

Run `python reproduce_example4.py OUTPUT_DIRECTORY`. Only the two files
Designs/Section43/k7_{Product,Vertex}.csv are inputs. The model is coded here
independently using reference indicators and signed endpoints. Integer score
updates make exact ties reproducible, without a floating-point tolerance.
"""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal, getcontext, ROUND_HALF_UP
from fractions import Fraction
from itertools import combinations, product
from math import lcm
from pathlib import Path
from statistics import median

import numpy as np
import sympy as sp

getcontext().prec = 60
HERE = Path(__file__).resolve().parent
DATA = HERE / "Designs" / "Section43"
BUDGETS = (29, 58, 145, 290)
P = 29
# Columns for intercept with shared terms, Lookahead, weight decay, dropout,
# skip connection and augmentation, respectively.
BLOCKS = ((0, 4), (4, 7), (7, 9), (9, 17), (17, 21), (21, 29))
REFERENCE_N = lcm(16, 5, 567)


def require(test, message):
    if not test:
        raise ValueError(message)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def determinant(matrix):
    return int(sp.Matrix(matrix.tolist()).to_DM().det())


def integers(matrix):
    return np.array([[int(x) for x in row] for row in matrix.tolist()], dtype=object)


def pct(value, places=2):
    return format(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), "f")


def efficiency(det, n, reference_det):
    """D-efficiency in percent using integer Gram determinants before taking the root."""
    if det == 0:
        return Decimal(0)
    a, b = det * REFERENCE_N ** P, reference_det * n ** P
    require(0 < a <= b, "Determinant outside the permitted range")
    return Decimal(100) * (Decimal(a) / Decimal(b)) ** (Decimal(1) / P)


def reference(out):
    """Generate the construction in Proposition S1, using zero-based shape IDs."""
    first = []
    for u, v in product((-1, 1), repeat=2):
        first.extend([
            (0, 0, u*v, u*v, u*v, u*v, -v),
            (u, v, -1, u, -u, 1, v),
            (u, v, -u*v, u*v, u*v, -u*v, -v),
            (u, v, 1, -u, u, -1, -u*v),
        ])
    array = np.array(first, dtype=np.int64)
    w = array[:, 2:]
    require(np.array_equal(w.T @ w, 16 * np.eye(5, dtype=int)), "W is not orthogonal")
    require(not (w.T @ np.c_[np.ones(16, int), array[:, 0]**2, array[:, :2]]).any(),
            "W is correlated with Lookahead")
    x = []
    for i, (row, shape, r) in enumerate(product(first, range(7), range(9))):
        u, v, s1, s2, s3, c1, c2 = row
        for d, a in product(range(5), range(9)):
            wd = (i // 336 + a) % 3
            rate = 0 if r == 0 else (-1 if r <= 4 else 1)
            x.append([1, s1, s2, s3, u*u, u, v, wd > 0, (0, -1, 1)[wd], r > 0, rate]
                     + [r > 0 and shape == k for k in range(6)]
                     + [d <= 1, d == 2, d == 3, (d <= 1)*(2*d-1),
                        3 <= a <= 4, 5 <= a <= 6, a < 3, a == 7,
                        (3 <= a <= 4)*(2*a-7), (5 <= a <= 6)*(2*a-11),
                        c1*(a < 3), c2*(a < 3)])
    x = np.asarray(x, dtype=np.int64)
    require(x.shape == (45360, P), "Unexpected exact construction size")
    header = ('intercept,S1,S2,S3,LA,LA_step_size,LA_steps,WD,WD_decay,DO,DO_rate,'
              'shape1,shape2,shape3,shape4,shape5,shape6,SD,SS,Std,SD_probability,'
              'MU,CM,CO,AT,MU_magnitude,CM_probability,CO_probability,CO_patch_ratio')
    np.savetxt(out/'proposition_S1_model_matrix.csv', x, fmt='%d', delimiter=',',header=header,comments='')
    g = x.T @ x
    # Independently check joint moments across the additive blocks.
    for (l, r), (j, k) in combinations(BLOCKS, 2):
        require(np.array_equal(g[l:r, j:k] * len(x), np.outer(g[l:r, 0], g[0, j:k])),
                "Nonzero cross-block covariance")
    events = [((x[:, 5] == 1) & (x[:, 6] == 1)).sum(), x[:, 19].sum(),
              ((x[:, 11] == 1) & (x[:, 21:25].sum(axis=1) == 0)).sum()]
    require([Fraction(int(c), len(x)) for c in events] ==
            [Fraction(3, 16), Fraction(1, 5), Fraction(8, 567)], "Lower-bound event mismatch")
    require(determinant(g) > 0, "Singular reference design")
    return g


def model_row(row):
    def sign(field, low):
        value = row[field]
        return 0 if value == "~" else (-1 if value == low else 1)
    return ([1, int(row["BN"]), int(row["SWA"]), int(row["SE"]),
             row["LA"] == "on", sign("LA_step_size", "0.5"), sign("LA_steps", "1"),
             row["WD"] == "on", sign("WD_decay", "0.00001"),
             row["DO"] == "on", sign("DO_rate", "0")]
            + [row["DO_shape"] == str(j) for j in range(1, 7)]
            + [row["SC"] == s for s in ("SD", "SS", "Std")]
            + [sign("SD_probability", "0")]
            + [row["Augmentation"] == s for s in ("MU", "CM", "CO", "AT")]
            + [sign(k, "0") for k in ("MU_magnitude", "CM_probability",
                                       "CO_probability", "CO_patch_ratio")])


def load_design(name, g):
    with (DATA / f"k7_{name}.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    x = np.array([model_row(r) for r in rows], dtype=np.int64)
    mass = np.array([int(r["exact_count"]) for r in rows], dtype=np.int64)
    total = int(mass.sum())
    require(all(Fraction(r["weight_fraction"]) == Fraction(int(v), total)
                for r, v in zip(rows, mass)), "Rational weights do not match counts")
    require(len(set(map(tuple, x))) == len(x), "Duplicate support setting")
    require(np.array_equal((x.T @ (x * mass[:, None])) * REFERENCE_N, g * total),
            "Support does not reproduce M*")
    require(mass.min() > 0 and max(BUDGETS) * mass.max() < total,
            "The zero initial counts used for these four budgets no longer apply")
    branches = defaultdict(dict)
    for r, line, v in zip(rows, x, mass):
        b = tuple(r[k] for k in ("LA", "WD", "DO", "SC", "Augmentation"))
        branches[b][tuple(line)] = int(v)
    levels = [sorted({b[i] for b in branches}) for i in range(5)]
    h = [[int(b[i] == u and b[j] == v) for b in branches]
         for i, j in combinations(range(5), 2) for u, v in product(levels[i], levels[j])]
    rank = sp.Matrix(h).rank()
    require(rank == 47 and (len(x), len(branches)) ==
            {"Product": (9584, 160), "Vertex": (3756, 47)}[name], "Branch support mismatch")
    groups = {}
    for b, group in branches.items():
        denominator = sum(group.values())
        groups[b] = {point: Fraction(count, denominator) for point, count in group.items()}
    return rows, x, mass, groups


def greedy_paths(x, g, include_unrestricted):
    """Compute all four budgets as prefixes, since every initial count is zero.

    A symmetric integer matrix H and a positive denominator d represent a
    quadratic form H/d. For each row x_i the stored score is x_i' H x_i.
    The common denominator is immaterial when comparing candidates. All
    entries are Python integers. A block decomposition speeds up X @ b.
    """
    blocks = []
    for l, r in BLOCKS:
        reps, idx = np.unique(x[:, l:r], axis=0, return_inverse=True)
        blocks.append((l, r, reps.astype(object), idx.reshape(-1)))

    def project(b):
        return sum((reps @ b[l:r])[idx] for l, r, reps, idx in blocks)

    # In original coordinates the initial projection metric is proportional
    # to M*^{-1}. A positive common scale makes its entries integers.
    inv = sp.Matrix(g.tolist()).inv(method="DM")
    scale = lcm(*(int(v.q) for v in inv))
    h = integers(scale * inv)
    d = 1
    xo = x.astype(object)
    scores = np.sum((xo @ h) * xo, axis=1)
    require(all(v * REFERENCE_N == P * scale for v in scores), "Wrong initial sensitivity")
    order = []
    # Each projection subtracts H x_j x_j' H / (x_j' H x_j) from H.
    for _ in range(P):
        j = int(scores.argmax())  # NumPy takes the smallest index in a tie.
        t = scores[j]
        require(t > 0, "Projection step failed to increase rank")
        order.append(j)
        b = h @ xo[j]
        v = project(b)
        h = (t*h - np.outer(b, b)) // d
        scores = (t*scores - v*v) // d
        d = t
    require(not h.any() and not scores.any(), "Residual projection is nonzero at full rank")

    # At full rank H is the adjugate and d the determinant of the Gram
    # matrix. The rank-one inverse update replaces d by d + x_j' H x_j.
    first = x[order]
    gram = sp.Matrix((first.T @ first).tolist())
    start_det = int(gram.to_DM().det())
    start_h = integers(gram.inv(method="DM") * start_det)
    start_scores = np.sum((xo @ start_h) * xo, axis=1)
    paths = {}
    for mode in (["algorithm", "sequential"] if include_unrestricted else ["algorithm"]):
        path = list(order)
        h, d, scores = start_h, start_det, start_scores
        used = np.zeros(len(x), dtype=bool)
        used[path] = True
        while len(path) < max(BUDGETS):
            eligible = scores.copy()
            if mode == "algorithm":
                eligible[used] = -1
            j = int(eligible.argmax())
            path.append(j)
            used[j] = True
            t = d + scores[j]
            b = h @ xo[j]
            v = project(b)
            h = (t*h - np.outer(b, b)) // d
            scores = (t*scores - v*v) // d
            d = t
            if len(path) in BUDGETS:
                selected = x[path]
                check = selected.T @ selected
                require(d == determinant(check) and
                        np.array_equal(check.astype(object) @ h, d*np.eye(P, dtype=object)),
                        "Integer leverage update failed")
        paths[mode] = path
    return paths


def exchange(x, ids, chosen, ref_det):
    """Find the best feasible one-point exchange until no improvement remains."""
    chosen = np.sort(chosen)
    records = []
    while True:
        b = x[chosen]
        matrix = sp.Matrix(b.tolist())
        det = int(matrix.to_DM().det())
        adj = integers(matrix.inv(method="DM") * det)
        # Replacing row i by x_j multiplies |det B| by |(X adj(B))[j,i]| / |det B|.
        bound = P * int(abs(x).max()) * int(abs(adj).max())
        require(bound < 2**63, "Exchange comparison would overflow")
        gains = np.abs(x @ adj.astype(np.int64))
        gains[chosen] = 0
        j, i = np.unravel_index(gains.argmax(), gains.shape)
        best = int(gains[j, i])
        current = efficiency(det**2, P, ref_det)
        improve = best > abs(det)
        records.append(dict(completed_exchanges=len(records), efficiency_pct=pct(current, 15),
                            displayed_pct=pct(current), next_drop_id=ids[chosen[i]] if improve else "",
                            next_add_id=ids[j] if improve else "",
                            best_next_abs_det_ratio=str(Fraction(best, abs(det)))))
        if not improve:
            break
        chosen[i] = j
        chosen.sort()
    require(len(records) == 9, "Unexpected exchange path length")
    return records


def reproduce(out):
    out.mkdir(parents=True, exist_ok=True)
    g = reference(out)
    ref_det = determinant(g)
    print(f"Proposition S1: {REFERENCE_N:,} runs, rank {P}.")
    main, supp, detail, draws, selections, checks = [], [], [], [], [], []
    results = {n: {} for n in BUDGETS}
    for name in ("Product", "Vertex"):
        rows, x, mass, groups = load_design(name, g)
        total = int(mass.sum())
        support_ids = np.array([int(r["support_id"]) for r in rows])
        require(np.all(np.diff(support_ids) > 0), "Expected ascending support IDs")
        if name == "Product":
            full_groups = groups
        else:
            require(all(full_groups[b] == points for b, points in groups.items()),
                    "The two designs have different conditional distributions")
        print(f"{name}: {len(rows):,} points, {len(groups)} branches, all 841 moments match.")
        paths = greedy_paths(x, g, name == "Product")
        for rule, path in paths.items():
            selections.extend(dict(design=name, rule=rule, step=i, support_id=support_ids[j])
                              for i, j in enumerate(path, 1))
        if name == "Product":
            exchanges = exchange(x, support_ids, paths["algorithm"][:P], ref_det)
            diverge = next((i for i, pair in enumerate(zip(paths["algorithm"], paths["sequential"]), 1)
                            if pair[0] != pair[1]), None)
            print(f"First divergence from unrestricted addition at step {diverge}.")
        for n in BUDGETS:
            idx = paths["algorithm"][:n]
            count = np.bincount(idx, minlength=len(x))
            archived = np.array([int(r[f"N_{n}"]) for r in rows])
            require(np.array_equal(count, archived), f"Stored count mismatch: {name}, N={n}")
            require(np.all(np.abs(count * total - n * mass) < total), "Pointwise bound violated")
            require(count.sum() == n, "Budget mismatch")
            y = x[idx]
            results[n][name] = efficiency(determinant(y.T @ y), n, ref_det)
            check = dict(design=name, runs=n, support_points=len(rows), branches=len(groups),
                         max_target_count=f"{n*int(mass.max())/total:.10f}",
                         initial_runs=int((mass*n//total).sum()), count_mismatches=int(sum(count != archived)),
                         distinct_selected=int(sum(count > 0)), rank=P)
            checks.append(check)
            if name == "Vertex":
                continue
            seq = x[paths["sequential"][:n]]
            results[n]["Sequential"] = efficiency(determinant(seq.T @ seq), n, ref_det)
            # Exact nearest-integer prefix counts, with ties to even.
            pref = [round(Fraction(n*int(v), total)) for v in np.cumsum(mass)]
            cum = np.diff([0] + pref)
            results[n]["Cumulative"] = efficiency(determinant(x.T @ (cum[:, None] * x)), n, ref_det)
            # Use the supplied study's PCG64 stream and support order.
            rng = np.random.Generator(np.random.PCG64([20261214, 7, n, 0, 0]))
            sample = []
            prob = mass / total
            for rep in range(1, 101):
                draw = x[rng.choice(len(x), n, replace=True, p=prob)]
                value = efficiency(determinant(draw.T @ draw), n, ref_det)
                sample.append(value)
                draws.append(dict(runs=n, replicate=rep, efficiency_pct=pct(value, 12),
                                  singular=int(value == 0)))
            results[n]["Random"] = median(sample)
            check["singular_draws_of_100"] = sum(v == 0 for v in sample)
            check["sequential_distinct"] = len(set(paths["sequential"][:n]))
            check["same_sequence"] = int(idx == paths["sequential"][:n])

    for n in BUDGETS:
        r = results[n]
        main.append(dict(runs=n, runs_per_parameter=n//P,
                         pct_of_45360=pct(Decimal(100*n)/REFERENCE_N),
                         product_pct=pct(r["Product"]), vertex_pct=pct(r["Vertex"])))
        detail.append(dict(runs=n, **{k.lower()+"_pct": pct(v, 12) for k, v in r.items()}))
    for key, label in (("Random", "Random sampling"), ("Cumulative", "Cumulative rounding"),
                       ("Sequential", "Sequential addition"), ("Product", "Algorithm 1, product weights"),
                       ("Vertex", "Algorithm 1, vertex weights")):
        supp.append(dict(method=label, **{f"N_{n}_pct": pct(results[n][key]) for n in BUDGETS}))
    for filename, records in (("main_table", main), ("table_S1_d_efficiency", supp),
                              ("efficiencies", detail), ("checks", checks),
                              ("selection_order", selections), ("random_samples", draws),
                              ("exchanges", exchanges)):
        write_table(out / (filename+".csv"), records)

    print("Table S1. D-efficiency (%)".ljust(33), *(f"{n:>7}" for n in BUDGETS))
    for row in supp:
        print(row["method"].ljust(33), *(f"{row[f'N_{n}_pct']:>7}" for n in BUDGETS))
    print("Best one-point exchange:", exchanges[1]["efficiency_pct"]+"%",
          "rounded directly to", exchanges[1]["displayed_pct"]+"%.")
    print("After eight exchanges:", exchanges[-1]["displayed_pct"]+"%.")
    print("All eight archived allocations match point by point. Results:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, nargs="?", default=HERE/"results"/"example4")
    reproduce(parser.parse_args().output_directory)
