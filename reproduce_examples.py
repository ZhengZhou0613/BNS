#!/usr/bin/env python3
"""Reproduce Examples 1-3, Table 1 and the five-block constructions in Section 3.4.

Usage: python reproduce_examples.py OUTPUT_DIRECTORY

Requires Python 3.9+, NumPy, SciPy (with scipy.optimize.milp) and SymPy.
No data or other scripts are required. All design files have one row per
distinct support point. 'count' is its multiplicity in a common integer
representation, 'total' the sum of these counts and 'weight' the exact mass.
An empty nested field denotes an inactive factor. Branch levels are 1 and 2.
The three-state code used internally in Example 3 is 0 (off), -1 or 1 (on).

The script compares information matrices by integer cross multiplication.
It checks determinant formulas and the first two examples' sensitivities
symbolically. The integer solver checks small run-size feasibility under the
fixed conditional arrays. The analytical lower bounds are in Section 2.1 of the supplement.
"""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sympy import Matrix, Rational, expand, symbols

SIGNS = (-1, 1)
STATES = (0, -1, 1)
BLOCKS = tuple(range(5))
PAIRS = tuple(combinations(BLOCKS, 2))
STAR = tuple((0, j) for j in BLOCKS[1:])
TRIANGLE = ((0, 1), (0, 2), (1, 2))
REWIRED = ((0, 1), (0, 2), (1, 3), (0, 4))
ARRAY_SIZES = (1, 2, 4, 4, 8, 8)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def weighted_row(point, count, total):
    return (*point, count, total, str(Fraction(count, total)))


def gram(design, regressors):
    """Return the unnormalized integer information matrix and run count."""
    x = np.array([regressors(row) for row in design], dtype=np.int64)
    c = np.array(list(design.values()), dtype=np.int64)
    check(np.all(c > 0), "A nonpositive multiplicity was found")
    return x.T @ (c[:, None] * x), int(c.sum())


def information(design, regressors):
    g, n = gram(design, regressors)
    return Matrix(g.tolist()) / n


def equal_information(candidate, reference, regressors, label):
    a, n = gram(candidate, regressors)
    b, m = gram(reference, regressors)
    check(np.array_equal(m * a, n * b), label + ": information mismatch")


def verify_sensitivity(m, row, expected, label):
    a = Matrix(row)
    actual = (a.T * m.inv() * a)[0]
    check(expand(actual - expected) == 0, label + ": sensitivity mismatch")


class Archive:
    def __init__(self, directory):
        self.directory = directory
        self.summary = []

    def record(self, name, design, fields, model, determinant, support, total,
               decode=lambda x: x, prefix=None):
        check((len(design), sum(design.values())) == (support, total),
              name + ": wrong support size or total count")
        m = information(design, model)
        det = m.det(method="domain-ge")
        check(det == determinant, name + ": determinant mismatch")
        rows = [weighted_row(decode(row), c, total) for row, c in design.items()]
        if prefix is not None:
            fields = ("table1_row", *fields)
            rows = [(prefix(point), *row) for point, row in zip(design, rows)]
        write_csv(self.directory / (name + ".csv"),
                  (*fields, "count", "total", "weight"), rows)
        self.summary.append((name, support, total, m.rows, str(det)))
        return m

    def finish(self):
        write_csv(self.directory / "examples_summary.csv",
                  ("design", "support", "total", "parameters", "determinant"),
                  self.summary)


def examples_1_and_2(out):
    # The last two columns vanish in the inactive branch in Example 1.
    def model1(row):
        b, n, s = row
        return (1, s, 3 - 2*b, n, n*n)

    design1 = {(b, n, s): 1 for b, n in [(1, -1), (1, 0), (1, 1), (2, 0)]
               for s in SIGNS}
    m = out.record("example1", design1, ("B", "N", "S"), model1,
                   Rational(1, 16), 8, 8,
                   lambda row: (row[0], row[1] if row[0] == 1 else None, row[2]))
    x, y, s = symbols("x y s")
    # For |s|, |x| <= 1 both expressions are at most 5.
    verify_sensitivity(m, model1((1, x, s)), 4+s*s-6*x*x*(1-x*x), "Example 1 on")
    verify_sensitivity(m, model1((2, 0, s)), 4+s*s, "Example 1 off")

    for interaction in (True, False):
        # The qualitative levels 1 and 2 have contrasts 1 and -1.
        def model2(row):
            b, u, v, level = row
            return (1, 3-2*b, u, v) + ((u*v,) if interaction else ()) + (
                3-2*level if b == 2 else 0,)

        def decode2(row):
            b, u, v, level = row
            return (1, u, v, None) if b == 1 else (2, None, None, level)

        design2 = {(1, u, v, 0): 1 if interaction else 3
                   for u, v in product(SIGNS, repeat=2)}
        design2.update({(2, 0, 0, level): 1 if interaction else 4 for level in (1, 2)})
        name = "example2_" + ("interaction" if interaction else "additive")
        det = Rational(64, 729) if interaction else Rational(432, 3125)
        m = out.record(name, design2, ("B", "N11", "N12", "N21"), model2,
                       det, 6, 6 if interaction else 20, decode2)
        # On [-1,1]^2 these expressions are bounded by 6 and 5, respectively.
        target = (Rational(3, 2)*(1+x*x)*(1+y*y) if interaction
                  else Rational(5, 3)*(1+x*x+y*y))
        verify_sensitivity(m, model2((1, x, y, 0)), target, name)
        for level in (1, 2):
            verify_sensitivity(m, model2((2, 0, 0, level)), m.rows, name)


def branches(row):
    return tuple(2 if v == 0 else 1 for v in row)


def decode5(row):
    return (*branches(row), *(v if v else None for v in row))


def model5(edges=()):
    """Full-rank coding with b = 1 for on and -1 for off, and U = 0 for off."""
    def vector(row):
        blocks = [(1 if v else -1, v) for v in row]
        main = [v for block in blocks for v in block]
        pair = [v*w for i, j in edges for v in blocks[i] for w in blocks[j]]
        return (1, *main, *pair)
    return vector


def local_rows(b):
    a = b.count(1)
    size = ARRAY_SIZES[a]
    for row in product(SIGNS, repeat=size.bit_length()-1):
        active = list(row)
        if a >= 3:
            active.append(-row[0]*row[1])
        if a == 5:
            active.append(-row[0]*row[2])
        it = iter(active)
        yield tuple(next(it) if level == 1 else 0 for level in b)


def margin(design, subset, project=lambda row: row):
    result = Counter()
    for row, c in design.items():
        values = project(row)
        result[tuple(values[i] for i in subset)] += c
    return result


def uniform(design, subset):
    cells = margin(design, subset)
    return len(cells) == 3**len(subset) and len(set(cells.values())) == 1


def record5(out, name, design, ref, size, n, edges=(), prefix=None):
    model = model5(edges)
    equal_information(design, ref, model, name)
    fields = tuple(f"{letter}{l+1}" for letter in ("B", "N") for l in BLOCKS)
    # In a centered basis a complete pair adds det(C_i tensor C_j)=(16/27)^4.
    det = Rational(16, 27)**(5 + 4*len(edges))
    out.record(name, design, fields, model, det, size, n, decode5, prefix)


def example3(out, ref):
    record5(out, "example3_product", ref, ref, 243, 243)
    reduced = {}
    for b in product((1, 2), repeat=5):
        a = b.count(1)
        rows = list(local_rows(b))
        check(len(set(rows)) == ARRAY_SIZES[a], "Conditional array size")
        # A cell with a active coordinates has mass 2^a/243.
        for row in rows:
            reduced[row] = 2**a // len(rows)
        conditional = {row: 1 for row in rows}
        factorial = {row: 1 for row in ref if branches(row) == b}
        equal_information(conditional, factorial, model5(), f"Cell {b}")
    record5(out, "example3_conditional", reduced, ref, 139, 243)

    # Table 1. First make blocks 2-5 all inactive or just one of them inactive.
    table, indices, summary = {}, {}, []
    for idx in range(5):
        tail = tuple(2 if idx == 0 or j == idx else 1 for j in range(1, 5))
        for first in (2, 1):
            b = (first, *tail)
            indices[b] = len(indices) + 1
            rows = list(local_rows(b))
            mass27 = (1 if idx == 0 else 2) * (1 if first == 2 else 2)
            count, rem = divmod(2*mass27, len(rows))
            check(rem == 0, "Table 1 weights must have denominator dividing 54")
            for row in rows:
                table[row] = count
            summary.append((indices[b], *b, len(rows), str(Fraction(mass27, 27)),
                            str(Fraction(count, 54)), 2*mass27))
    write_csv(out.directory / "table1_branches.csv",
              ("row", "B1", "B2", "B3", "B4", "B5", "points", "row_weight",
               "point_weight", "runs_at_54"), summary)
    record5(out, "table1", table, ref, 51, 54, prefix=lambda row: indices[branches(row)])
    check(Counter(table.values()) == {1: 48, 2: 3}, "Table 1 replication counts")
    for pair in PAIRS:
        check(margin(table, pair, branches) == {(1, 1): 24, (1, 2): 12,
                                                (2, 1): 12, (2, 2): 6},
              "Table 1 branch margin")
    return table


def signed(x):
    return (0, 1, -1)[x % 3]


def interaction_designs(out, ref, table):
    # The first two arrays are the star and triangle from Corollary 2.
    star = {(x, y, z, signed(y+z), signed(y-z)): 1
            for x, y, z in product(STATES, repeat=3)}
    triangle = {(x, y, z, signed(x+y+z), signed(x+y-z)): 1
                for x, y, z in product(STATES, repeat=3)}
    parity = {(*row, signed(-sum(row))): 1 for row in product(STATES, repeat=4)}
    record5(out, "star_27", star, ref, 27, 27, STAR)
    record5(out, "triangle_27", triangle, ref, 27, 27, TRIANGLE)
    record5(out, "rewired_81", parity, ref, 81, 81, REWIRED)
    equal_information(parity, ref, model5(PAIRS), "All ten pairs")
    check(all(uniform(parity, u) for u in combinations(BLOCKS, 4)),
          "Every four-column projection must be uniform")
    for design, edges in ((star, STAR), (triangle, TRIANGLE)):
        check(all(uniform(design, pair) for pair in PAIRS), "Two-way state margins")
        for i, j in edges:
            for k in set(BLOCKS) - {i, j}:
                check(uniform(design, (i, j, k)), "Required three-way margin")
    check(margin(table, BLOCKS, branches) ==
          Counter({b: 2*c for b, c in margin(star, BLOCKS, branches).items()}),
          "Table 1 and the 27-point star must have the same branch weights")
    for first in (1, 2):
        cell = {r: c for r, c in star.items() if branches(r)[0] == first}
        check(len(margin(cell, BLOCKS[1:], branches)) == 5, "Star branch count")
    for design, expected in ((table, Fraction(-8, 27)), (star, 0), (ref, 0)):
        moment = sum(r[0]*r[1]*r[4]*c for r, c in design.items())
        check(Fraction(moment, sum(design.values())) == expected, "U1 U2 U5 moment")

    # The affine family with all ten pairs. Its endpoint t=2 is realized by parity.
    counts = margin(parity, BLOCKS, branches)
    family = []
    for t in (-1, 0, 2):
        weights = {}
        for b in product((1, 2), repeat=5):
            a = b.count(1)
            weights[b] = 2**a + (-1)**a*t  # in units of 1/243
            if t == 2:
                check(weights[b] == 3*counts[b], "All-pairs allocation at t=2")
            family.append((t, *b, str(Fraction(weights[b], 243))))
        check(sum(weights.values()) == 243 and min(weights.values()) >= 0,
              "All-pairs weights")
        check(sum(w == 0 for w in weights.values()) == {-1: 1, 0: 0, 2: 5}[t],
              "Omitted combinations")
        for u in combinations(BLOCKS, 4):
            check(margin(weights, u) == margin(ref, u, branches),
                  "All-pairs branch margin")
    write_csv(out.directory / "all_pairs_allocations.csv",
              ("t", "B1", "B2", "B3", "B4", "B5", "weight"), family)
    return star


def exact_sizes(out, ref):
    # The six generating rows and column shifts in Section 2.1 of the supplement.
    seeds = ("00000", "00112", "01022", "01201", "02210", "02121")
    def array18(shift):
        return {tuple(STATES[(int(c)+t-shift*(j >= 3)) % 3]
                      for j, c in enumerate(row)): 1
                for t in range(3) for row in seeds}

    oa = array18(1)
    check(all(uniform(oa, pair) for pair in PAIRS), "OA(18,5,3,2)")
    check([len(margin(array18(s), BLOCKS, branches)) for s in (0, 1)] == [17, 12],
          "Number of occupied branch combinations in the shifted arrays")
    record5(out, "additive_18", oa, ref, 18, 18)

    # H has 40 rows and rank 16. The all-pairs equations add four-way margins.
    cells = list(product((1, 2), repeat=5))
    def incidence(groups):
        return np.array([[int(tuple(b[i] for i in u) == levels) for b in cells]
                         for u in groups for levels in product((1, 2), repeat=len(u))],
                        dtype=np.int64)

    h = incidence(PAIRS)
    h4 = incidence(combinations(BLOCKS, 4))
    check(h.shape == (40, 32) and Matrix(h.tolist()).rank() == 16, "Rank of H")
    check(Matrix(h4.tolist()).rank() == 31, "Rank with all pairs")

    # Independent small integer checks. Counts in each cell must be multiples
    # of its fixed array size. The target margin for every pair is (4,2,2,1)/9.
    sizes = np.array([ARRAY_SIZES[b.count(1)] for b in cells])
    a = h*sizes
    outcomes = []
    for n in range(9, 55, 9):
        rhs = np.tile([4, 2, 2, 1], len(PAIRS)) * (n//9)
        result = milp(np.zeros(len(cells)), integrality=np.ones(len(cells)),
                      bounds=Bounds(0, n//sizes),
                      constraints=LinearConstraint(a, rhs, rhs))
        check(result.status in (0, 2), "Integer solver returned " + result.message)
        feasible = result.status == 0
        if feasible:
            copies = np.rint(result.x).astype(np.int64)
            check(np.all(copies >= 0) and np.array_equal(a @ copies, rhs),
                  "Invalid integer feasibility certificate")
        check(feasible == (n == 54), f"Fixed conditional arrays, N={n}")
        outcomes.append((n, "yes" if feasible else "no"))
    write_csv(out.directory / "fixed_array_feasibility.csv",
              ("runs", "feasible"), outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    out = Archive(args.output_directory)
    examples_1_and_2(out)
    ref = {row: 1 for row in product(STATES, repeat=5)}
    table = example3(out, ref)
    interaction_designs(out, ref, table)
    exact_sizes(out, ref)
    out.finish()
    print(f"Verified {len(out.summary)} designs. CSV files saved in {out.directory}")


if __name__ == "__main__":
    main()
