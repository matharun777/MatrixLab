"""
Optimization techniques from scratch (23MAT206 Optimization Techniques).

 - golden section search          (1-D, no derivatives)
 - gradient descent (+ momentum)  (n-D, first order)
 - Newton's method                (n-D, second order)
 - least squares                  (normal equations and QR)
 - simplex method                 (linear programming)
 - Lagrange multipliers           (quadratic objective + linear equality constraints)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .matrix import Matrix, dot, lu_solve, norm

PHI = (math.sqrt(5) - 1) / 2          # 0.618...


@dataclass
class Result:
    x: list | float
    fx: float
    iterations: int
    converged: bool
    path: list = field(default_factory=list)      # every point visited (for plotting)


def golden_section(f, a, b, tol=1e-8, max_iter=200):
    """Minimum of a unimodal f on [a, b]. The interval shrinks by 0.618 each step."""
    c, d = b - PHI * (b - a), a + PHI * (b - a)
    fc, fd = f(c), f(d)
    path = []
    for k in range(max_iter):
        path.append((a + b) / 2)
        if b - a < tol:
            x = (a + b) / 2
            return Result(x, f(x), k, True, path)
        if fc < fd:                      # minimum is in [a, d]
            b, d, fd = d, c, fc
            c = b - PHI * (b - a)
            fc = f(c)
        else:                            # minimum is in [c, b]
            a, c, fc = c, d, fd
            d = a + PHI * (b - a)
            fd = f(d)
    x = (a + b) / 2
    return Result(x, f(x), max_iter, False, path)


def numerical_gradient(f, x, h=1e-6):
    g = []
    for i in range(len(x)):
        xp, xm = x[:], x[:]
        xp[i] += h
        xm[i] -= h
        g.append((f(xp) - f(xm)) / (2 * h))          # central difference
    return g


def gradient_descent(f, x0, grad=None, lr=0.1, momentum=0.0, tol=1e-8, max_iter=10_000):
    """
    x_{k+1} = x_k - lr * grad f(x_k)            (plain)
    v = momentum * v - lr * grad;  x += v       (heavy-ball momentum)
    Stops when the gradient is (almost) zero.
    """
    grad = grad or (lambda x: numerical_gradient(f, x))
    x = [float(v) for v in x0]
    v = [0.0] * len(x)
    path = [x[:]]
    f0 = abs(f(x)) + 1.0
    for k in range(1, max_iter + 1):
        g = grad(x)
        if norm(g) < tol:
            return Result(x, f(x), k, True, path)
        v = [momentum * vi - lr * gi for vi, gi in zip(v, g)]
        x = [xi + vi for xi, vi in zip(x, v)]
        fx = f(x)
        if math.isnan(fx) or fx > 1e8 * f0:
            return Result(x, float("inf"), k, False, path)      # learning rate too big -> diverged
        path.append(x[:])
    return Result(x, f(x), max_iter, False, path)


def numerical_hessian(f, x, h=1e-4):
    n = len(x)
    H = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            def shifted(di, dj):
                y = x[:]
                y[i] += di
                y[j] += dj
                return f(y)
            H[i][j] = (shifted(h, h) - shifted(h, -h) - shifted(-h, h) + shifted(-h, -h)) / (4 * h * h)
    return Matrix(H)


def newton(f, x0, grad=None, hess=None, tol=1e-10, max_iter=100):
    """x_{k+1} = x_k - H^{-1} g. Converges quadratically near the minimum."""
    grad = grad or (lambda x: numerical_gradient(f, x))
    hess = hess or (lambda x: numerical_hessian(f, x))
    x = [float(v) for v in x0]
    path = [x[:]]
    for k in range(1, max_iter + 1):
        g = grad(x)
        if norm(g) < tol:
            return Result(x, f(x), k, True, path)
        P, L, U = hess(x).lu()
        step = lu_solve(P, L, U, g)                # solve H * step = g instead of inverting H
        x = [xi - si for xi, si in zip(x, step)]
        path.append(x[:])
    return Result(x, f(x), max_iter, False, path)


# ---------------------------------------------------------------------- least squares
def least_squares(A: Matrix, b, method="qr"):
    """
    Minimise ||Ax - b||.
      normal equations: (A^T A) x = A^T b   (simple, but squares the condition number)
      qr:               R x = Q^T b         (more accurate)
    """
    b = [float(v) for v in b]
    if method == "normal":
        AtA = A.T @ A
        P, L, U = AtA.lu()
        return lu_solve(P, L, U, A.T @ b)
    Q, R = A.qr()
    qtb = Q.T @ b
    n = R.n
    x = [0.0] * n
    for i in reversed(range(n)):                    # back substitution on upper triangular R
        x[i] = (qtb[i] - sum(R.rows[i][j] * x[j] for j in range(i + 1, n))) / R.rows[i][i]
    return x


def fit_polynomial(xs, ys, degree):
    """Least-squares polynomial fit. Returns coefficients c0 + c1 x + c2 x^2 ..."""
    A = Matrix([[float(x) ** p for p in range(degree + 1)] for x in xs])     # Vandermonde matrix
    return least_squares(A, ys)


def r_squared(xs, ys, coeffs):
    pred = [sum(c * x ** p for p, c in enumerate(coeffs)) for x in xs]
    mean = sum(ys) / len(ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - mean) ** 2 for y in ys)
    return 1 - ss_res / ss_tot if ss_tot else 1.0


# ---------------------------------------------------------------------- linear programming
class LPError(Exception):
    pass


def simplex(c, A, b, max_iter=100):
    """
    Maximise  c.x   subject to  A x <= b,  x >= 0   (b >= 0, so the origin is feasible).
    Tableau simplex with Bland's rule (no cycling).
    Returns (x, optimal value, list of tableaus for showing the working).
    """
    m, n = len(A), len(c)
    if any(v < 0 for v in b):
        raise LPError("This simplex needs b >= 0 (use two-phase / Big-M otherwise)")
    # tableau rows: [A | I | b], last row: [-c | 0 | 0]
    T = [list(map(float, A[i])) + [1.0 if j == i else 0.0 for j in range(m)] + [float(b[i])] for i in range(m)]
    T.append([-float(v) for v in c] + [0.0] * m + [0.0])
    basis = [n + i for i in range(m)]                # slack variables start in the basis
    history = [([r[:] for r in T], basis[:])]
    for _ in range(max_iter):
        z = T[-1]
        entering = next((j for j in range(n + m) if z[j] < -1e-12), None)      # Bland: lowest index
        if entering is None:
            x = [0.0] * (n + m)
            for i, bv in enumerate(basis):
                x[bv] = T[i][-1]
            return x[:n], T[-1][-1], history
        ratios = [(T[i][-1] / T[i][entering], basis[i], i) for i in range(m) if T[i][entering] > 1e-12]
        if not ratios:
            raise LPError("Unbounded: the objective can grow forever")
        _, _, leave = min(ratios)                      # minimum ratio test
        piv = T[leave][entering]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m + 1):
            if i != leave and abs(T[i][entering]) > 1e-15:
                f = T[i][entering]
                T[i] = [a - f * bb for a, bb in zip(T[i], T[leave])]
        basis[leave] = entering
        history.append(([r[:] for r in T], basis[:]))
    raise LPError("Too many iterations")


# ---------------------------------------------------------------------- Lagrange multipliers
def lagrange_quadratic(Q: Matrix, c, A: Matrix, b):
    """
    Minimise 1/2 x^T Q x + c.x  subject to  A x = b.
    Setting the gradient of the Lagrangian to zero gives the KKT system
        [ Q  A^T ] [ x      ]   [ -c ]
        [ A   0  ] [ lambda ] = [  b ]
    which is linear, so we just solve it.
    """
    n, k = Q.n, A.m
    K = [Q.rows[i] + [A.rows[j][i] for j in range(k)] for i in range(n)] + \
        [A.rows[j] + [0] * k for j in range(k)]
    P, L, U = Matrix(K).lu()
    sol = lu_solve(P, L, U, [-float(v) for v in c] + [float(v) for v in b])
    x, lam = sol[:n], sol[n:]
    fx = 0.5 * dot(x, Q.to_float() @ x) + dot(c, x)
    return x, lam, fx
