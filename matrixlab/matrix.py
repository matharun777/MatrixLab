"""
Matrix class written from scratch (no NumPy) - 23MAT117 Linear Algebra.

Integer / Fraction matrices stay EXACT (Python's fractions.Fraction), so row reduction
shows the same fractions you'd get by hand. Float matrices are used for the numerical
algorithms (QR, eigenvalues, SVD).
"""
from __future__ import annotations

import cmath
import math
from fractions import Fraction
from numbers import Number

EPS = 1e-10


def _is_zero(x) -> bool:
    return x == 0 if isinstance(x, (int, Fraction)) else abs(x) < EPS


def _fmt(x) -> str:
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        if abs(x) < EPS:
            return "0"
        return f"{x:.4g}"
    return str(x)


class Matrix:
    # ------------------------------------------------------------------ construction
    def __init__(self, rows):
        rows = [list(r) for r in rows]
        if not rows or not rows[0]:
            raise ValueError("Matrix needs at least one row and one column")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("All rows must have the same length")
        if not all(isinstance(v, Number) for r in rows for v in r):
            raise TypeError("Matrix entries must be numbers")
        self.rows = rows

    @classmethod
    def identity(cls, n):
        return cls([[1 if i == j else 0 for j in range(n)] for i in range(n)])

    @classmethod
    def zeros(cls, m, n):
        return cls([[0] * n for _ in range(m)])

    @classmethod
    def from_columns(cls, cols):
        return cls([list(r) for r in zip(*cols)])

    @classmethod
    def parse(cls, text: str):
        """'1 2 3; 4 5 6' or one row per line. Accepts fractions like 1/2 and decimals."""
        lines = [ln for ln in text.replace(";", "\n").splitlines() if ln.strip()]

        def num(tok):
            tok = tok.strip()
            if "/" in tok:
                return Fraction(tok)
            if any(c in tok for c in ".eE"):
                return float(tok)
            return int(tok)
        try:
            return cls([[num(t) for t in ln.replace(",", " ").split()] for ln in lines])
        except (ValueError, ZeroDivisionError) as e:
            raise ValueError(f"Could not read the matrix: {e}") from None

    # ------------------------------------------------------------------ basics
    @property
    def shape(self):
        return len(self.rows), len(self.rows[0])

    @property
    def m(self):
        return len(self.rows)

    @property
    def n(self):
        return len(self.rows[0])

    def is_square(self):
        return self.m == self.n

    def __getitem__(self, idx):
        i, j = idx
        return self.rows[i][j]

    def col(self, j):
        return [r[j] for r in self.rows]

    def copy(self):
        return Matrix([r[:] for r in self.rows])

    def exact(self):
        """Convert ints/floats-that-are-whole to Fractions for exact elimination."""
        def conv(v):
            if isinstance(v, float):
                return Fraction(v).limit_denominator(10**6)
            return Fraction(v)
        return Matrix([[conv(v) for v in r] for r in self.rows])

    def to_float(self):
        return Matrix([[float(v) for v in r] for r in self.rows])

    @property
    def T(self):
        return Matrix([list(c) for c in zip(*self.rows)])

    # ------------------------------------------------------------------ operators
    def _check_same(self, other):
        if self.shape != other.shape:
            raise ValueError(f"Shapes {self.shape} and {other.shape} don't match")

    def __add__(self, other):
        self._check_same(other)
        return Matrix([[a + b for a, b in zip(r, s)] for r, s in zip(self.rows, other.rows)])

    def __sub__(self, other):
        self._check_same(other)
        return Matrix([[a - b for a, b in zip(r, s)] for r, s in zip(self.rows, other.rows)])

    def __neg__(self):
        return self * -1

    def __mul__(self, k):
        if isinstance(k, Matrix):
            return self @ k
        return Matrix([[k * v for v in r] for r in self.rows])

    __rmul__ = __mul__

    def __matmul__(self, other):
        if isinstance(other, list):                       # matrix @ vector
            if len(other) != self.n:
                raise ValueError("Vector length doesn't match")
            return [sum(a * b for a, b in zip(r, other)) for r in self.rows]
        if self.n != other.m:
            raise ValueError(f"Can't multiply {self.shape} by {other.shape}: inner sizes differ")
        cols = list(zip(*other.rows))
        return Matrix([[sum(a * b for a, b in zip(r, c)) for c in cols] for r in self.rows])

    def __pow__(self, k: int):
        if not self.is_square() or k < 0:
            raise ValueError("Power needs a square matrix and k >= 0")
        result, base = Matrix.identity(self.n), self
        while k:                                           # fast exponentiation, O(log k) products
            if k & 1:
                result = result @ base
            base = base @ base
            k >>= 1
        return result

    def __eq__(self, other):
        return isinstance(other, Matrix) and self.shape == other.shape and all(
            _is_zero(a - b) for r, s in zip(self.rows, other.rows) for a, b in zip(r, s))

    def allclose(self, other, tol=1e-8):
        return self.shape == other.shape and all(
            abs(a - b) <= tol * (1 + abs(b)) for r, s in zip(self.rows, other.rows) for a, b in zip(r, s))

    def __repr__(self):
        return f"Matrix({self.rows})"

    def __str__(self):
        cells = [[_fmt(v) for v in r] for r in self.rows]
        w = [max(len(cells[i][j]) for i in range(self.m)) for j in range(self.n)]
        return "\n".join("[ " + "  ".join(c.rjust(w[j]) for j, c in enumerate(r)) + " ]" for r in cells)

    def trace(self):
        if not self.is_square():
            raise ValueError("Trace needs a square matrix")
        return sum(self.rows[i][i] for i in range(self.n))

    def is_symmetric(self):
        return self.is_square() and self == self.T

    # ------------------------------------------------------------------ row reduction
    def rref(self, steps=None, exact=True):
        """
        Reduced row echelon form by Gauss-Jordan elimination.
        If a list is passed as `steps`, each row operation is appended as text,
        eg. "R2 -> R2 - 3*R1".  Returns (rref_matrix, pivot_columns).
        """
        A = self.exact() if exact and not self._has_float() else self.to_float() if self._has_float() else self.copy()
        rows = [r[:] for r in A.rows]
        m, n = A.shape
        pivots = []
        r = 0
        for c in range(n):
            if r == m:
                break
            # choose pivot: exact -> first non-zero, float -> largest (partial pivoting for stability)
            candidates = [i for i in range(r, m) if not _is_zero(rows[i][c])]
            if not candidates:
                continue
            p = max(candidates, key=lambda i: abs(rows[i][c])) if A._has_float() else candidates[0]
            if p != r:
                rows[r], rows[p] = rows[p], rows[r]
                _log(steps, f"R{r + 1} <-> R{p + 1}", rows)
            pv = rows[r][c]
            if pv != 1:
                rows[r] = [v / pv for v in rows[r]]
                _log(steps, f"R{r + 1} -> R{r + 1} / ({_fmt(pv)})", rows)
            for i in range(m):
                if i != r and not _is_zero(rows[i][c]):
                    f = rows[i][c]
                    rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
                    _log(steps, f"R{i + 1} -> R{i + 1} - ({_fmt(f)})*R{r + 1}", rows)
            pivots.append(c)
            r += 1
        cleaned = [[0.0 if isinstance(v, float) and abs(v) < EPS else v for v in row] for row in rows]
        return Matrix(cleaned), pivots

    def _has_float(self):
        return any(isinstance(v, float) for r in self.rows for v in r)

    def rank(self):
        return len(self.rref()[1])

    def determinant(self):
        """Elimination to upper triangular form: det = (+/-) product of pivots. O(n^3)."""
        if not self.is_square():
            raise ValueError("Determinant needs a square matrix")
        A = self.to_float() if self._has_float() else self.exact()
        rows = [r[:] for r in A.rows]
        n, det = self.n, 1
        for c in range(n):
            p = max(range(c, n), key=lambda i: abs(rows[i][c])) if A._has_float() else \
                next((i for i in range(c, n) if rows[i][c] != 0), None)
            if p is None or _is_zero(rows[p][c]):
                return 0
            if p != c:
                rows[c], rows[p] = rows[p], rows[c]
                det = -det                               # a row swap flips the sign
            det *= rows[c][c]
            for i in range(c + 1, n):
                f = rows[i][c] / rows[c][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[c])]
        return det

    def cofactor_determinant(self):
        """Laplace expansion along the first row - O(n!) - only to compare with determinant()."""
        if not self.is_square():
            raise ValueError("Determinant needs a square matrix")
        if self.n == 1:
            return self.rows[0][0]
        return sum((-1) ** j * self.rows[0][j] * self.minor(0, j).cofactor_determinant() for j in range(self.n))

    def minor(self, i, j):
        return Matrix([r[:j] + r[j + 1:] for k, r in enumerate(self.rows) if k != i])

    def inverse(self, steps=None):
        """Gauss-Jordan on [A | I]."""
        if not self.is_square():
            raise ValueError("Only square matrices have an inverse")
        n = self.n
        aug = Matrix([r + [1 if i == j else 0 for j in range(n)] for i, r in enumerate(self.rows)])
        R, pivots = aug.rref(steps)
        if pivots[:n] != list(range(n)):
            raise ValueError("Matrix is singular (determinant 0) - no inverse")
        return Matrix([r[n:] for r in R.rows])

    # ------------------------------------------------------------------ fundamental subspaces
    def null_space(self):
        """Basis of {x : Ax = 0}. One vector per free variable."""
        R, pivots = self.rref()
        free = [j for j in range(self.n) if j not in pivots]
        basis = []
        for f in free:
            v = [Fraction(0) if not self._has_float() else 0.0] * self.n
            v[f] = 1
            for row, pc in enumerate(pivots):
                v[pc] = -R.rows[row][f]
            basis.append(v)
        return basis

    def column_space(self):
        """Pivot columns of the ORIGINAL matrix form a basis of the column space."""
        return [self.col(j) for j in self.rref()[1]]

    def solve(self, b):
        """
        Solve Ax = b. Returns a dict:
          kind: 'unique' | 'infinite' | 'none'
          x: particular solution, null: list of direction vectors (x = x0 + t1*v1 + ...)
        """
        if len(b) != self.m:
            raise ValueError("b must have one entry per row of A")
        aug = Matrix([r + [bi] for r, bi in zip(self.rows, b)])
        R, pivots = aug.rref()
        n = self.n
        if n in pivots:                                   # pivot in the b column -> 0 = non-zero
            return {"kind": "none", "x": None, "null": [], "rank_A": len(pivots) - 1, "rank_Ab": len(pivots)}
        zero = 0.0 if R._has_float() else Fraction(0)
        x = [zero] * n
        for row, pc in enumerate(pivots):
            x[pc] = R.rows[row][n]
        null = self.null_space()
        return {"kind": "unique" if not null else "infinite", "x": x, "null": null,
                "rank_A": len(pivots), "rank_Ab": len(pivots)}

    # ------------------------------------------------------------------ decompositions
    def lu(self):
        """PA = LU with partial pivoting (Doolittle). Returns P, L, U as float matrices."""
        if not self.is_square():
            raise ValueError("LU here is for square matrices")
        n = self.n
        U = [list(map(float, r)) for r in self.rows]
        L = [[0.0] * n for _ in range(n)]
        perm = list(range(n))
        for c in range(n):
            p = max(range(c, n), key=lambda i: abs(U[i][c]))
            if abs(U[p][c]) < EPS:
                raise ValueError("Matrix is singular - LU with pivoting failed")
            U[c], U[p] = U[p], U[c]
            L[c], L[p] = L[p], L[c]
            perm[c], perm[p] = perm[p], perm[c]
            for i in range(c + 1, n):
                L[i][c] = U[i][c] / U[c][c]
                U[i] = [a - L[i][c] * b for a, b in zip(U[i], U[c])]
        for i in range(n):
            L[i][i] = 1.0
        P = Matrix([[1.0 if perm[i] == j else 0.0 for j in range(n)] for i in range(n)])
        return P, Matrix(L), Matrix(U)

    def qr(self):
        """A = QR by modified Gram-Schmidt. Q has orthonormal columns, R is upper triangular."""
        A = self.to_float()
        m, n = A.shape
        V = [A.col(j) for j in range(n)]
        Q, R = [], [[0.0] * n for _ in range(n)]
        for j in range(n):
            v = V[j][:]
            for i, q in enumerate(Q):
                R[i][j] = dot(q, v)
                v = [a - R[i][j] * b for a, b in zip(v, q)]
            R[j][j] = norm(v)
            if R[j][j] < EPS:
                raise ValueError("Columns are linearly dependent - QR (Gram-Schmidt) needs independent columns")
            Q.append([a / R[j][j] for a in v])
        return Matrix.from_columns(Q), Matrix(R)

    # ------------------------------------------------------------------ eigen
    def power_iteration(self, iters=1000, tol=1e-12):
        """Dominant eigenvalue/eigenvector: repeatedly multiply and normalise."""
        A = self.to_float()
        v = [1.0 / math.sqrt(self.n)] * self.n
        lam = 0.0
        for _ in range(iters):
            w = A @ v
            nw = norm(w)
            if nw < EPS:
                return 0.0, v
            w = [x / nw for x in w]
            new_lam = dot(w, A @ w)                        # Rayleigh quotient
            if abs(new_lam - lam) < tol:
                return new_lam, w
            v, lam = w, new_lam
        return lam, v

    def hessenberg(self):
        """
        Similar matrix (same eigenvalues) with zeros below the first sub-diagonal, using
        Householder reflections H = I - 2vv^T:  A <- H A H.  Makes the QR algorithm faster and
        lets us test convergence by looking at the sub-diagonal only.
        """
        A = [list(map(float, r)) for r in self.rows]
        n = self.n
        for k in range(n - 2):
            x = [A[i][k] for i in range(k + 1, n)]
            alpha = norm(x)
            if alpha < EPS:
                continue
            v = x[:]
            v[0] += math.copysign(alpha, x[0])            # avoid cancellation
            vn = norm(v)
            v = [a / vn for a in v]
            # left multiply rows k+1..n-1:  A <- A - 2 v (v^T A)
            for j in range(n):
                s = sum(v[i] * A[k + 1 + i][j] for i in range(len(v)))
                for i in range(len(v)):
                    A[k + 1 + i][j] -= 2 * v[i] * s
            # right multiply columns k+1..n-1:  A <- A - 2 (A v) v^T
            for i in range(n):
                s = sum(A[i][k + 1 + j] * v[j] for j in range(len(v)))
                for j in range(len(v)):
                    A[i][k + 1 + j] -= 2 * s * v[j]
            for i in range(k + 2, n):
                A[i][k] = 0.0                               # exact zeros (only rounding noise was there)
        return Matrix(A)

    def eigenvalues(self, max_iter=500):
        """
        Shifted QR algorithm:
          1. reduce A to Hessenberg form H (same eigenvalues)
          2. repeat  H - mu*I = QR,  H <- RQ + mu*I   (QR done with Givens rotations, O(n^2) per step)
             mu = Wilkinson shift = eigenvalue of the bottom 2x2 block closest to the corner.
             It may be complex, which lets complex-conjugate eigenvalues converge too.
          3. when the last sub-diagonal entry is ~0 the corner entry is an eigenvalue:
             drop the last row/column (deflation) and continue on the smaller matrix.
        """
        if not self.is_square():
            raise ValueError("Eigenvalues need a square matrix")
        H = [row[:] for row in self.hessenberg().rows]
        scale = max(1.0, max(abs(v) for r in H for v in r))
        vals = []
        k = len(H)
        iters = 0
        while k > 0:
            if k == 1:
                vals.append(H[0][0])
                break
            # deflation test on the last sub-diagonal entry
            if abs(H[k - 1][k - 2]) < 1e-14 * (abs(H[k - 1][k - 1]) + abs(H[k - 2][k - 2]) + scale * 1e-2):
                vals.append(H[k - 1][k - 1])
                k -= 1
                iters = 0
                continue
            a, b, c, d = H[k - 2][k - 2], H[k - 2][k - 1], H[k - 1][k - 2], H[k - 1][k - 1]
            root = cmath.sqrt(((a - d) / 2) ** 2 + b * c)
            mu1, mu2 = (a + d) / 2 + root, (a + d) / 2 - root
            if k == 2:                                     # last 2x2 block: solve exactly
                vals += [mu1, mu2]
                break
            mu = mu1 if abs(mu1 - d) < abs(mu2 - d) else mu2
            if iters in (20, 40):                          # "exceptional shift" if progress stalls
                mu = d + abs(H[k - 1][k - 2]) * (1.5 if iters == 20 else -1.3)
            _qr_step(H, k, mu)
            iters += 1
            if iters > max_iter:
                raise ArithmeticError("QR algorithm did not converge")
        cleaned = []
        for z in vals:
            z = complex(z)
            cleaned.append(z.real if abs(z.imag) < 1e-9 * scale else complex(round(z.real, 12), z.imag))
        return sorted(cleaned, key=lambda z: (-abs(z), -z.real if isinstance(z, complex) else -z,
                                              -(z.imag if isinstance(z, complex) else 0)))

    def eigenvector(self, lam):
        """Eigenvector for a real eigenvalue by inverse iteration: solve (A - (lam+eps)I) y = x repeatedly."""
        n = self.n
        B = self.to_float() - Matrix.identity(n) * (lam + 1e-9)
        x = [1.0] * n
        P, L, U = B.lu()
        for _ in range(30):
            y = lu_solve(P, L, U, x)
            ny = norm(y)
            x = [v / ny for v in y]
        k = max(range(n), key=lambda i: abs(x[i]))           # make the largest entry positive
        return [v if x[k] > 0 else -v for v in x]

    def svd(self):
        """
        Singular values and vectors from the eigen-decomposition of A^T A:
        sigma_i = sqrt(lambda_i), v_i = eigenvectors, u_i = A v_i / sigma_i.
        Fine for small matrices (the demo uses NumPy for a whole image).
        """
        A = self.to_float()
        if A.m < A.n:                                       # use the smaller Gram matrix: A = U S V^T <=> A^T = V S U^T
            U, s, V = A.T.svd()
            return V, s, U
        lams = [l.real if isinstance(l, complex) else l for l in (A.T @ A).eigenvalues()]
        lams = sorted((max(l, 0.0) for l in lams), reverse=True)
        sigmas, Vs, Us = [], [], []
        top = math.sqrt(lams[0]) if lams else 0.0
        for lam in lams:
            s = math.sqrt(lam)
            if s < 1e-7 * max(top, 1.0):                    # numerically zero -> rank deficient
                continue
            v = (A.T @ A).eigenvector(lam)
            for prev in Vs:                                 # keep v orthogonal to earlier ones (repeated sigmas)
                v = [a - dot(prev, v) * b for a, b in zip(v, prev)]
            v = [a / norm(v) for a in v]
            sigmas.append(s)
            Vs.append(v)
            Us.append([a / s for a in A @ v])
        return Us, sigmas, Vs


# ---------------------------------------------------------------------- vector helpers
def dot(u, v):
    if len(u) != len(v):
        raise ValueError("Vectors have different lengths")
    return sum(a * b for a, b in zip(u, v))


def norm(v):
    return math.sqrt(sum(float(a) * float(a) for a in v))


def project(u, onto):
    """Projection of u onto the line through `onto`."""
    k = dot(u, onto) / dot(onto, onto)
    return [k * a for a in onto]


def gram_schmidt(vectors):
    """Orthonormal basis of span(vectors); dependent vectors are skipped."""
    basis = []
    for v in vectors:
        w = [float(a) for a in v]
        for q in basis:
            w = [a - dot(q, w) * b for a, b in zip(w, q)]
        if norm(w) > 1e-9:
            basis.append([a / norm(w) for a in w])
    return basis


def linearly_independent(vectors):
    return Matrix.from_columns(vectors).rank() == len(vectors)


def lu_solve(P, L, U, b):
    """Solve LUx = Pb by forward then back substitution - O(n^2)."""
    n = len(b)
    pb = P @ [float(v) for v in b]
    y = [0.0] * n
    for i in range(n):
        y[i] = pb[i] - sum(L.rows[i][j] * y[j] for j in range(i))
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(U.rows[i][j] * x[j] for j in range(i + 1, n))) / U.rows[i][i]
    return x


def _qr_step(H, k, mu):
    """
    One shifted QR step on the leading k x k part of a Hessenberg matrix H (list of lists), in place:
    H - mu I = QR with Givens rotations G_i that zero H[i+1][i]; then H <- R Q + mu I.
    Works with complex numbers (c is real, s may be complex).
    """
    for i in range(k):
        H[i][i] -= mu
    rots = []
    for i in range(k - 1):
        x, y = H[i][i], H[i + 1][i]
        r = math.hypot(abs(x), abs(y))
        if r == 0:
            c, s = 1.0, 0.0
        elif x == 0:
            c, s = 0.0, 1.0
        else:
            c = abs(x) / r
            s = (x / abs(x)) * (y.conjugate() if isinstance(y, complex) else y) / r
        rots.append((c, s))
        sc = s.conjugate() if isinstance(s, complex) else s
        for j in range(i, k):                       # rows i, i+1  <-  G * rows
            u, v = H[i][j], H[i + 1][j]
            H[i][j] = c * u + s * v
            H[i + 1][j] = -sc * u + c * v
    for i, (c, s) in enumerate(rots):               # columns i, i+1  <-  columns * G^H
        sc = s.conjugate() if isinstance(s, complex) else s
        for j in range(min(i + 2, k - 1) + 1):
            u, v = H[j][i], H[j][i + 1]
            H[j][i] = c * u + sc * v
            H[j][i + 1] = -s * u + c * v
    for i in range(k):
        H[i][i] += mu


def _log(steps, text, rows):
    if steps is not None:
        steps.append((text, Matrix([r[:] for r in rows])))
