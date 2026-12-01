"""Every from-scratch result is checked against NumPy.   Run:  python -m pytest -v"""
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matrixlab import (Matrix, fit_polynomial, golden_section, gradient_descent, gram_schmidt,  # noqa: E402
                       lagrange_quadratic, least_squares, linearly_independent, newton, pca, simplex)
from matrixlab.optimize import LPError, r_squared  # noqa: E402

rng = random.Random(1)


def rand_matrix(m, n, lo=-9, hi=9):
    return Matrix([[rng.randint(lo, hi) for _ in range(n)] for _ in range(m)])


def as_np(A):
    return np.array([[float(v) for v in r] for r in A.rows])


# ---------------------------------------------------------------- basics
def test_parse_and_ops():
    A = Matrix.parse("1 2; 3 4")
    B = Matrix.parse("1/2, 0\n0 1")
    assert A.shape == (2, 2) and B[0, 0] == Fraction(1, 2)
    assert (A + A) == A * 2
    assert (A @ Matrix.identity(2)) == A
    assert (A ** 5) == Matrix(np.linalg.matrix_power(as_np(A), 5).astype(int).tolist())
    assert A.T.rows == [[1, 3], [2, 4]]
    assert A.trace() == 5
    with pytest.raises(ValueError):
        A @ Matrix([[1, 2, 3]])
    with pytest.raises(ValueError):
        Matrix([[1, 2], [3]])
    with pytest.raises(ValueError):
        Matrix.parse("1 2; x 4")


def test_rref_is_exact_and_logs_steps():
    A = Matrix([[1, 2, 3], [2, 4, 7], [1, 1, 1]])
    steps = []
    R, pivots = A.rref(steps)
    assert pivots == [0, 1, 2]
    assert R == Matrix.identity(3)
    assert all(isinstance(v, Fraction) for r in R.rows for v in r)     # no float rounding
    assert steps and "R2" in steps[0][0]


@pytest.mark.parametrize("trial", range(40))
def test_det_inverse_rank_against_numpy(trial):
    n = rng.randint(1, 5)
    A = rand_matrix(n, n)
    assert math.isclose(float(A.determinant()), np.linalg.det(as_np(A)), rel_tol=1e-9, abs_tol=1e-6)
    assert A.rank() == np.linalg.matrix_rank(as_np(A))
    if A.determinant() != 0:
        assert np.allclose(as_np(A.inverse()), np.linalg.inv(as_np(A)))
        assert (A @ A.inverse()) == Matrix.identity(n)
    else:
        with pytest.raises(ValueError, match="singular"):
            A.inverse()


def test_cofactor_matches_elimination():
    for _ in range(10):
        A = rand_matrix(4, 4)
        assert A.cofactor_determinant() == A.determinant()


def test_float_matrices_use_pivoting():
    A = Matrix([[1e-20, 1.0], [1.0, 1.0]])                 # tiny pivot would destroy accuracy without pivoting
    sol = A.solve([1.0, 2.0])
    assert sol["kind"] == "unique"
    assert np.allclose(sol["x"], np.linalg.solve(as_np(A), [1, 2]))


# ---------------------------------------------------------------- systems + subspaces
def test_solve_three_cases():
    unique = Matrix([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]).solve([8, -11, -3])
    assert unique["kind"] == "unique" and unique["x"] == [2, 3, -1]
    inf = Matrix([[1, 2, 1], [2, 4, 3]]).solve([4, 9])
    assert inf["kind"] == "infinite" and len(inf["null"]) == 1
    A = Matrix([[1, 2, 1], [2, 4, 3]])
    for t in (-2, 0, 5):                                    # every point on the line solves it
        x = [a + t * v for a, v in zip(inf["x"], inf["null"][0])]
        assert A @ x == [4, 9]
    none = Matrix([[1, 1], [2, 2]]).solve([1, 3])
    assert none["kind"] == "none" and none["rank_A"] == 1 and none["rank_Ab"] == 2


def test_rank_nullity_theorem():
    for _ in range(20):
        m, n = rng.randint(1, 5), rng.randint(1, 6)
        A = rand_matrix(m, n, -3, 3)
        nulls = A.null_space()
        assert A.rank() + len(nulls) == n                   # rank + nullity = number of columns
        for v in nulls:
            assert all(x == 0 for x in A @ v)
        assert len(A.column_space()) == A.rank()


def test_vectors():
    basis = gram_schmidt([[1, 1, 0], [1, 0, 1], [0, 1, 1], [2, 1, 1]])    # 4th is dependent
    assert len(basis) == 3
    G = np.array(basis)
    assert np.allclose(G @ G.T, np.eye(3))
    assert linearly_independent([[1, 0], [0, 1]]) and not linearly_independent([[1, 2], [2, 4]])


# ---------------------------------------------------------------- decompositions
def test_lu_and_qr():
    for _ in range(15):
        n = rng.randint(2, 5)
        A = rand_matrix(n, n).to_float()
        if abs(A.determinant()) < 1e-9:
            continue
        P, L, U = A.lu()
        assert (P @ A).allclose(L @ U)
        assert all(abs(U.rows[i][j]) < 1e-12 for i in range(n) for j in range(i))
        Q, R = A.qr()
        assert (Q @ R).allclose(A)
        assert (Q.T @ Q).allclose(Matrix.identity(n))


def test_eigen_symmetric_against_numpy():
    for _ in range(15):
        n = rng.randint(2, 5)
        B = rand_matrix(n, n)
        S = B + B.T                                         # symmetric -> real eigenvalues
        mine = sorted(v.real if isinstance(v, complex) else v for v in S.eigenvalues())
        assert np.allclose(mine, sorted(np.linalg.eigvalsh(as_np(S))), atol=1e-6)
        lam = mine[-1]
        v = S.eigenvector(lam)
        assert np.allclose(as_np(S) @ v, lam * np.array(v), atol=1e-6)    # A v = lambda v


def test_eigen_special_cases():
    assert np.allclose(sorted(Matrix([[2, 0], [0, 3]]).eigenvalues()), [2, 3])
    rot = Matrix([[0, -1], [1, 0]]).eigenvalues()              # 90 degree rotation: no real eigenvectors
    assert sorted(z.imag for z in rot) == [-1, 1]
    lam, v = Matrix([[2, 1], [1, 3]]).power_iteration()
    assert math.isclose(lam, max(np.linalg.eigvalsh([[2, 1], [1, 3]])), rel_tol=1e-9)
    A = Matrix([[4, 1], [2, 3]])
    assert math.isclose(sum(v.real if isinstance(v, complex) else v for v in A.eigenvalues()), A.trace())


def test_svd_against_numpy():
    for _ in range(10):
        A = rand_matrix(rng.randint(2, 4), rng.randint(2, 4))
        U, s, V = A.svd()
        expected = [x for x in np.linalg.svd(as_np(A), compute_uv=False) if x > 1e-9]
        assert np.allclose(s, expected, atol=1e-6)
        rebuilt = sum(si * np.outer(u, v) for si, u, v in zip(s, U, V))
        assert np.allclose(rebuilt, as_np(A), atol=1e-6)


# ---------------------------------------------------------------- optimization
def test_golden_section():
    r = golden_section(lambda x: (x - 2) ** 2 + 1, 0, 5)
    assert r.converged and math.isclose(r.x, 2, abs_tol=1e-6)


def test_gradient_descent_vs_newton():
    f = lambda x: (x[0] - 3) ** 2 + 10 * (x[1] + 1) ** 2
    gd = gradient_descent(f, [0, 0], lr=0.04)
    mom = gradient_descent(f, [0, 0], lr=0.04, momentum=0.6)
    nt = newton(f, [0, 0])
    for r in (gd, mom, nt):
        assert r.converged and np.allclose(r.x, [3, -1], atol=1e-5)
    assert mom.iterations < gd.iterations               # momentum helps on this narrow valley
    assert nt.iterations <= 3                            # Newton solves a quadratic in one step
    bad = gradient_descent(f, [0, 0], lr=0.2)            # too big for the steep direction
    assert not bad.converged


def test_rosenbrock_newton():
    f = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
    r = newton(f, [-1.2, 1.0])
    assert np.allclose(r.x, [1, 1], atol=1e-4)


def test_least_squares():
    xs = [i / 4 for i in range(20)]
    ys = [2 + 3 * x - 0.5 * x * x + (0.01 if i % 2 else -0.01) for i, x in enumerate(xs)]
    c = fit_polynomial(xs, ys, 2)
    assert np.allclose(c, np.polyfit(xs, ys, 2)[::-1], atol=1e-8)
    assert r_squared(xs, ys, c) > 0.999
    A = Matrix([[1.0, x] for x in xs])
    assert np.allclose(least_squares(A, ys, "qr"), least_squares(A, ys, "normal"), atol=1e-8)


def test_simplex():
    x, z, history = simplex([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])     # classic Wyndor problem
    assert np.allclose(x, [2, 6]) and math.isclose(z, 36)
    assert len(history) >= 2
    with pytest.raises(LPError, match="Unbounded"):
        simplex([1, 1], [[1, -1]], [1])
    with pytest.raises(LPError):
        simplex([1], [[1]], [-1])


def test_lagrange():
    # minimise x^2 + y^2 subject to x + y = 1  ->  x = y = 0.5, lambda = -1
    x, lam, fx = lagrange_quadratic(Matrix([[2, 0], [0, 2]]), [0, 0], Matrix([[1, 1]]), [1])
    assert np.allclose(x, [0.5, 0.5]) and math.isclose(fx, 0.5) and np.allclose(lam, [-1])


def test_pca_matches_numpy():
    data = [[rng.gauss(0, 3), 0, 0] for _ in range(60)]
    for row in data:
        row[1] = 0.8 * row[0] + rng.gauss(0, 0.5)
        row[2] = rng.gauss(0, 0.3)
    res = pca(data, k=2)
    X = np.array(data) - np.mean(data, axis=0)
    w, v = np.linalg.eigh(np.cov(X.T))
    assert np.allclose(sorted(res["eigenvalues"]), sorted(w), atol=1e-6)
    assert abs(abs(np.dot(res["components"][0], v[:, -1])) - 1) < 1e-6      # same direction (up to sign)
    assert res["explained"][0] > 0.9
