"""
Interactive calculator:   python -m matrixlab
"""
from fractions import Fraction

from .matrix import Matrix, gram_schmidt, linearly_independent
from .optimize import LPError, golden_section, simplex


def ask(prompt):
    try:
        return input(prompt)
    except EOFError:
        return "0"


def read_matrix(name="A"):
    print(f"Enter matrix {name}: one row per line, numbers separated by spaces (fractions like 1/2 allowed).")
    print("Finish with an empty line.")
    lines = []
    while True:
        line = ask("  ")
        if not line.strip():
            break
        lines.append(line)
    return Matrix.parse("\n".join(lines))


def fmt(v):
    if isinstance(v, complex):
        return f"{v.real:.4g} {'+' if v.imag >= 0 else '-'} {abs(v.imag):.4g}i"
    if isinstance(v, Fraction):
        return str(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def vec(v):
    return "(" + ", ".join(fmt(x) for x in v) + ")"


def show_rref(A):
    steps = []
    R, pivots = A.rref(steps)
    for text, M in steps:
        print(f"\n{text}\n{M}")
    print(f"\nRREF:\n{R}\nPivot columns: {[p + 1 for p in pivots]}   Rank = {len(pivots)}")


def show_properties(A):
    print(f"Shape {A.m} x {A.n},  rank {A.rank()}")
    if A.is_square():
        d = A.determinant()
        print(f"Determinant: {fmt(d)}   Trace: {fmt(A.trace())}   Symmetric: {A.is_symmetric()}")
        if d != 0:
            print(f"Inverse:\n{A.inverse()}")
        else:
            print("Singular - no inverse.")
    print("Null space basis:", [vec(v) for v in A.null_space()] or "{0}")
    print("Column space basis:", [vec(v) for v in A.column_space()])
    print(f"rank + nullity = {A.rank()} + {len(A.null_space())} = {A.n} (number of columns)")


def solve_system(A):
    b = [Fraction(x) for x in ask(f"b (one number per row, {A.m} numbers): ").replace(",", " ").split()]
    r = A.solve(b)
    print(f"rank(A) = {r['rank_A']}, rank([A|b]) = {r['rank_Ab']}")
    if r["kind"] == "none":
        print("No solution: the system is inconsistent.")
    elif r["kind"] == "unique":
        print("Unique solution x =", vec(r["x"]))
    else:
        terms = " + ".join(f"t{i + 1}*{vec(v)}" for i, v in enumerate(r["null"]))
        print(f"Infinitely many solutions: x = {vec(r['x'])} + {terms}")


def decompositions(A):
    if A.is_square():
        try:
            P, L, U = A.lu()
            print(f"PA = LU\nP =\n{P}\nL =\n{L}\nU =\n{U}")
        except ValueError as e:
            print("LU:", e)
    try:
        Q, R = A.qr()
        print(f"\nA = QR (Gram-Schmidt)\nQ =\n{Q}\nR =\n{R}")
    except ValueError as e:
        print("QR:", e)
    U, s, V = A.svd()
    print("\nSingular values:", ", ".join(fmt(x) for x in s))


def eigen(A):
    vals = A.eigenvalues()
    print("Eigenvalues:", ", ".join(fmt(v) for v in vals))
    for v in vals:
        if not isinstance(v, complex):
            print(f"  lambda = {fmt(v)}:  eigenvector {vec(A.eigenvector(v))}")
    print(f"Check: sum = {fmt(sum(vals))} = trace {fmt(A.trace())}")


def lp():
    print("Maximise c.x subject to Ax <= b, x >= 0")
    c = [float(x) for x in ask("c (objective coefficients): ").split()]
    A = read_matrix("A (constraints)")
    b = [float(x) for x in ask("b (right-hand sides): ").split()]
    try:
        x, z, hist = simplex(c, A.rows, b)
        print(f"Optimal x = {vec(x)},  maximum = {z:g}  ({len(hist) - 1} pivot steps)")
    except LPError as e:
        print(e)


def vectors():
    print("Enter vectors as rows.")
    M = read_matrix("of vectors")
    rows = [list(r) for r in M.rows]
    print("Linearly independent:", linearly_independent(rows))
    print("Orthonormal basis (Gram-Schmidt):")
    for q in gram_schmidt(rows):
        print("  ", vec(q))


def golden():
    expr = ask("f(x) = (Python expression, eg. (x-2)**2 + 1): ")
    a, b = (float(v) for v in ask("interval a b: ").split())
    r = golden_section(lambda x: eval(expr, {"__builtins__": {}}, {"x": x}), a, b)
    print(f"minimum near x = {r.x:.8g}, f(x) = {r.fx:.8g}, {r.iterations} iterations")


MENU = [
    ("Row reduce (RREF) with steps", show_rref, True),
    ("Determinant, inverse, rank, subspaces", show_properties, True),
    ("Solve Ax = b", solve_system, True),
    ("LU / QR / SVD", decompositions, True),
    ("Eigenvalues and eigenvectors", eigen, True),
    ("Vectors: independence + Gram-Schmidt", vectors, False),
    ("Linear programming (simplex)", lp, False),
    ("1-D minimisation (golden section)", golden, False),
]


def main():
    while True:
        print("\n========== MatrixLab ==========")
        for i, (label, _, _) in enumerate(MENU, 1):
            print(f" {i}. {label}")
        print(" 0. Exit")
        choice = ask("Choice: ").strip()
        if choice == "0":
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(MENU):
            print("Invalid choice.")
            continue
        _, fn, needs_matrix = MENU[int(choice) - 1]
        try:
            fn(read_matrix()) if needs_matrix else fn()
        except (ValueError, ArithmeticError, SyntaxError, NameError, TypeError) as e:
            print("Error:", e)


if __name__ == "__main__":
    main()
