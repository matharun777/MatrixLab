# 🧮 MatrixLab: Linear Algebra and Optimisation from Scratch

A Python library and interactive calculator that implements the algorithms from **23MAT117 Linear Algebra**
and **23MAT206 Optimization Techniques** **without NumPy**: row reduction, determinants, inverses, the four
fundamental subspaces, LU/QR/SVD, eigenvalues (shifted QR algorithm), PCA, gradient descent, Newton's method,
least squares, the simplex method and Lagrange multipliers.

NumPy is used **only in the tests**, to check every answer against a trusted library, and in the image-compression demo.

![PCA on student marks](docs/images/pca_students.png)

## Run it

```bash
pip install -r requirements.txt      # numpy, matplotlib, pytest (for tests and demos only)
python -m matrixlab                  # interactive calculator
python demos/run_demos.py            # regenerate the figures in docs/images
python -m pytest -v                  # 58 tests, comparing against NumPy
```

```
========== MatrixLab ==========
 1. Row reduce (RREF) with steps
 2. Determinant, inverse, rank, subspaces
 3. Solve Ax = b
 4. LU / QR / SVD
 5. Eigenvalues and eigenvectors
 6. Vectors: independence + Gram-Schmidt
 7. Linear programming (simplex)
 8. 1-D minimisation (golden section)
```

Example: solving a system with infinitely many solutions, with **exact fractions** and every row operation shown:

```
R2 -> R2 - (2)*R1          rank(A) = 2, rank([A|b]) = 2
R2 -> R2 / (-1)            Infinitely many solutions:
R1 -> R1 - (2)*R2          x = (3, 0, 1) + t1*(-2, 1, 0)
```

## Use it as a library

```python
from matrixlab import Matrix, gradient_descent, simplex, pca

A = Matrix.parse("2 1 -1; -3 -1 2; -2 1 2")
A.determinant()        # -1   (exact)
A.inverse()            # exact Fractions
A.solve([8, -11, -3])  # {'kind': 'unique', 'x': [2, 3, -1], ...}
A.eigenvalues()        # shifted QR algorithm
P, L, U = A.lu()       # PA = LU

simplex([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])   # x = (2, 6), z = 36
```

## What's implemented

### Linear algebra: `matrixlab/matrix.py`
| Topic | Method | Notes |
|---|---|---|
| Matrix operations | `+ - * @ **`, transpose, trace | operator overloading; `A ** k` uses fast exponentiation (O(log k) products) |
| Row reduction | `rref(steps)` | Gauss–Jordan; **exact `Fraction` arithmetic** for integer input, partial pivoting for floats; logs each row operation |
| Determinant | `determinant()`, `cofactor_determinant()` | elimination O(n³) vs Laplace expansion O(n!), and the tests check they agree |
| Inverse | `inverse()` | Gauss–Jordan on `[A | I]` |
| Systems | `solve(b)` | classifies **unique / infinite / none** using rank(A) vs rank([A|b]); gives a particular solution plus null-space directions |
| Subspaces | `null_space()`, `column_space()`, `rank()` | rank–nullity is checked on random matrices |
| Vectors | `dot`, `norm`, `project`, `gram_schmidt`, `linearly_independent` | |
| LU | `lu()` | PA = LU with partial pivoting |
| QR | `qr()` | modified Gram–Schmidt |
| Eigenvalues | `eigenvalues()` | **Hessenberg reduction (Householder) + shifted QR with Givens rotations + deflation**; uses the Wilkinson shift, which may be complex, so complex eigenvalues work too |
| Eigenvectors | `eigenvector(λ)`, `power_iteration()` | inverse iteration with LU; power method + Rayleigh quotient |
| SVD | `svd()` | from the eigen-decomposition of AᵀA (or AAᵀ when wider) |

### Optimisation: `matrixlab/optimize.py`
| Method | Function |
|---|---|
| Golden section search (1-D) | `golden_section(f, a, b)` |
| Gradient descent, with momentum | `gradient_descent(f, x0, lr, momentum)` (detects divergence) |
| Newton's method | `newton(f, x0)` (solves H·step = g with LU instead of inverting H) |
| Least squares | `least_squares(A, b, "qr" / "normal")`, `fit_polynomial(xs, ys, degree)`, `r_squared` |
| Linear programming | `simplex(c, A, b)`: tableau method, Bland's rule, detects unbounded problems |
| Equality-constrained QP | `lagrange_quadratic(Q, c, A, b)`: solves the KKT system |

### Statistics: `matrixlab/pca.py`
`pca(data, k)`: centre the data, build the covariance matrix, take its top-k eigenvectors with our own eigen solver, and project.

## Demos (`demos/run_demos.py`)

| | |
|---|---|
| ![](docs/images/eigen_transform.png) **Eigenvectors** are the directions a matrix only stretches. | ![](docs/images/optimizers.png) **Gradient descent vs momentum vs Newton** on a curved valley. |
| ![](docs/images/least_squares.png) **Least squares**: straight line vs quadratic fit. | ![](docs/images/simplex.png) **Simplex method** walking along the corners of the feasible region. |

![SVD image compression](docs/images/svd_compression.png)
**SVD image compression**: keeping only the 15 largest singular values stores 19% of the numbers and the picture is still clear.

## How the eigenvalue solver works

1. **Hessenberg form:** Householder reflections `H = I − 2vvᵀ` make every entry below the first sub-diagonal zero, without changing the eigenvalues.
2. **Shifted QR step:** factor `H − μI = QR` with Givens rotations, then set `H ← RQ + μI`. This is a similarity transform, so the eigenvalues stay the same, and the sub-diagonal entries shrink towards 0.
3. **Wilkinson shift μ:** the eigenvalue of the bottom 2×2 block closest to the corner. It gives roughly cubic convergence, and a complex μ handles complex eigenvalue pairs.
4. **Deflation:** once the bottom sub-diagonal entry is about 0, the corner entry is an eigenvalue. Remove that row and column and repeat on the smaller matrix.

Tested on 2,000 random matrices (symmetric, non-symmetric, 0/1) of size up to 8×8 against `numpy.linalg.eigvals`.
The only differences are for eigenvalues repeated 3 or more times, which no floating-point method can compute
to better than about 10⁻⁵. Our values still satisfy the characteristic polynomial to about 10⁻¹¹.

## Project structure

```
MatrixLab/
├── matrixlab/
│   ├── matrix.py      Matrix class + vector helpers (no NumPy)
│   ├── optimize.py    golden section, gradient descent, Newton, least squares, simplex, Lagrange
│   ├── pca.py         principal component analysis
│   └── __main__.py    interactive calculator (python -m matrixlab)
├── demos/run_demos.py figures for the README
├── tests/             58 tests, each checked against NumPy
└── docs/images/
```
