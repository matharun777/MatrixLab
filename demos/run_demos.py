"""
Generates every figure in docs/images/ using MatrixLab's own algorithms.
    python demos/run_demos.py
NumPy is used only to hold image pixels and for plotting grids; all the maths
(eigenvalues, PCA, least squares, gradient descent, simplex) comes from matrixlab.
"""
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from matrixlab import Matrix, fit_polynomial, gradient_descent, newton, pca, simplex  # noqa: E402
from matrixlab.optimize import r_squared  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
GREEN, ORANGE, BLUE, GREY = "#14532d", "#c2410c", "#1d4ed8", "#6b7280"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# --------------------------------------------------------------------- 1. eigenvectors as "directions that don't turn"
def demo_eigen():
    A = Matrix([[2.0, 1.0], [1.0, 3.0]])
    vals = A.eigenvalues()
    vecs = [A.eigenvector(v) for v in vals]
    t = np.linspace(0, 2 * math.pi, 200)
    circle = [[math.cos(a), math.sin(a)] for a in t]
    image = [A @ p for p in circle]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot(*zip(*circle), color=GREY, lw=1.2, label="unit circle")
    ax.plot(*zip(*image), color=GREEN, lw=2, label="after A")
    for lam, v in zip(vals, vecs):
        ax.annotate("", xy=(v[0], v[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
        ax.annotate("", xy=(lam * v[0], lam * v[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.5))
        ax.text(lam * v[0] * 1.05, lam * v[1] * 1.05, f"λ = {lam:.3f}", color=ORANGE)
    ax.set_aspect("equal")
    ax.axhline(0, color="#ddd", lw=0.8)
    ax.axvline(0, color="#ddd", lw=0.8)
    ax.set_title("A = [[2,1],[1,3]] turns the circle into an ellipse.\nEigenvectors only get stretched, by λ.")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "eigen_transform.png")


# --------------------------------------------------------------------- 2. SVD image compression
def make_image(size=160):
    """A synthetic grayscale picture (gradient sky, sun, hills, a building) so no download is needed."""
    y, x = np.mgrid[0:size, 0:size] / size
    img = 0.75 - 0.35 * y                                           # sky gradient
    img += 0.25 * np.exp(-(((x - 0.72) ** 2 + (y - 0.22) ** 2) / 0.006))   # sun
    hills = 0.62 + 0.08 * np.sin(6 * x) + 0.04 * np.sin(17 * x)
    img = np.where(y > hills, 0.25 + 0.15 * np.sin(40 * x) * (y - hills), img)  # hills with stripes
    building = (x > 0.18) & (x < 0.36) & (y > 0.32) & (y < 0.75)
    img = np.where(building, 0.12, img)
    windows = building & (np.sin(x * 140) > 0.3) & (np.sin(y * 110) > 0.2)
    img = np.where(windows, 0.85, img)
    return np.clip(img, 0, 1)


def demo_svd():
    img = make_image()
    # our SVD on the full 160x160 picture would take minutes in pure Python, so NumPy's SVD is used here;
    # tests/test_matrixlab.py checks that our svd() gives the same singular values on small matrices.
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    ranks = [1, 5, 15, 40]
    fig, axes = plt.subplots(1, len(ranks) + 2, figsize=(15, 3.2))
    for ax, k in zip(axes, ranks):
        approx = (U[:, :k] * s[:k]) @ Vt[:k]
        stored = k * (img.shape[0] + img.shape[1] + 1)
        ax.imshow(approx, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"rank {k}\n{100 * stored / img.size:.0f}% of the numbers")
        ax.axis("off")
    axes[len(ranks)].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[len(ranks)].set_title("original\n100%")
    axes[len(ranks)].axis("off")
    ax = axes[-1]
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    ax.plot(range(1, len(s) + 1), energy, color=GREEN)
    ax.set_xscale("log")
    ax.set_title("energy kept\nby the first k values")
    ax.set_xlabel("k")
    ax.axhline(0.99, color=ORANGE, ls="--", lw=1)
    save(fig, "svd_compression.png")


# --------------------------------------------------------------------- 3. gradient descent vs momentum vs Newton
def demo_optimizers():
    f = lambda p: (1 - p[0]) ** 2 + 5 * (p[1] - p[0] ** 2) ** 2       # a gentle Rosenbrock "banana" valley
    start = [-1.5, 2.0]
    runs = {
        "gradient descent (lr 0.01)": gradient_descent(f, start, lr=0.01, max_iter=4000),
        "with momentum 0.85": gradient_descent(f, start, lr=0.01, momentum=0.85, max_iter=4000),
        "Newton's method": newton(f, start),
    }
    xs, ys = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-1, 3, 300))
    zs = (1 - xs) ** 2 + 5 * (ys - xs ** 2) ** 2
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contour(xs, ys, zs, levels=np.logspace(-1.5, 2.5, 22), cmap="Greens", linewidths=0.8)
    for (name, r), color in zip(runs.items(), [BLUE, ORANGE, GREEN]):
        p = np.array(r.path)
        ax.plot(p[:, 0], p[:, 1], ".-", color=color, ms=3, lw=1.2, label=f"{name}: " + (f"{r.iterations} steps" if r.converged else f"not there after {r.iterations} steps"))
    ax.plot(1, 1, "*", color="black", ms=14, label="minimum (1, 1)")
    ax.plot(*start, "o", color="black")
    ax.set_title("Three ways down the same valley")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "optimizers.png")


# --------------------------------------------------------------------- 4. least squares
def demo_least_squares():
    rnd = random.Random(4)
    hours = [rnd.uniform(0, 10) for _ in range(40)]
    marks = [35 + 9.5 * h - 0.45 * h * h + rnd.gauss(0, 5) for h in hours]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter(hours, marks, color=GREY, s=18, label="students")
    xs = np.linspace(0, 10, 200)
    for deg, color in [(1, BLUE), (2, ORANGE)]:
        c = fit_polynomial(hours, marks, deg)
        ax.plot(xs, sum(ci * xs ** p for p, ci in enumerate(c)), color=color, lw=2,
                label=f"degree {deg}: R² = {r_squared(hours, marks, c):.3f}")
    ax.set_xlabel("study hours per week")
    ax.set_ylabel("exam marks")
    ax.set_title("Least squares (QR method): marks vs study hours")
    ax.legend(frameon=False)
    save(fig, "least_squares.png")


# --------------------------------------------------------------------- 5. PCA
def demo_pca():
    rnd = random.Random(7)
    subjects = ["Maths", "Physics", "Programming", "DSA", "English", "Economics"]
    data, groups = [], []
    for i in range(150):
        quant = rnd.gauss(0, 1)              # hidden "numerical" ability
        verbal = rnd.gauss(0, 1)             # hidden "language" ability
        group = 0 if quant > 0.4 else 1 if verbal > 0.4 else 2
        row = [65 + 12 * quant + rnd.gauss(0, 4), 62 + 11 * quant + rnd.gauss(0, 5),
               68 + 10 * quant + 3 * verbal + rnd.gauss(0, 5), 60 + 13 * quant + rnd.gauss(0, 5),
               70 + 11 * verbal + rnd.gauss(0, 4), 66 + 8 * verbal + 3 * quant + rnd.gauss(0, 5)]
        data.append(row)
        groups.append(group)
    res = pca(data, k=2)
    P = np.array(res["projected"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1.2]})
    names = ["strong in numbers", "strong in languages", "neither"]
    for g, color in zip(range(3), [GREEN, ORANGE, GREY]):
        pts = P[[i for i, x in enumerate(groups) if x == g]]
        ax1.scatter(pts[:, 0], pts[:, 1], s=14, color=color, label=names[g])
    ax1.set_xlabel(f"PC1 ({100 * res['explained'][0]:.0f}% of variance)")
    ax1.set_ylabel(f"PC2 ({100 * res['explained'][1]:.0f}% of variance)")
    ax1.set_title("150 students: 6 marks squeezed into 2 numbers")
    ax1.legend(frameon=False, fontsize=8)
    ratios = [v / sum(res["eigenvalues"]) for v in res["eigenvalues"]]
    ax2.bar(range(1, 7), ratios, color=GREEN)
    ax2.plot(range(1, 7), np.cumsum(ratios), "o-", color=ORANGE, label="cumulative")
    ax2.set_xlabel("principal component")
    ax2.set_title("explained variance (eigenvalues)")
    ax2.legend(frameon=False)
    comps = np.array(res["components"])
    y = np.arange(len(subjects))
    ax3.barh(y - 0.2, comps[0], height=0.4, color=GREEN, label="PC1")
    ax3.barh(y + 0.2, comps[1], height=0.4, color=ORANGE, label="PC2")
    ax3.set_yticks(y, subjects)
    ax3.axvline(0, color="#999", lw=0.8)
    ax3.set_title("what each component measures (eigenvectors)")
    ax3.legend(frameon=False)
    save(fig, "pca_students.png")


# --------------------------------------------------------------------- 6. linear programming
def demo_simplex():
    c, A, b = [3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18]
    x, z, history = simplex(c, A, b)
    fig, ax = plt.subplots(figsize=(6, 5))
    xs = np.linspace(0, 7, 400)
    ax.fill_between(xs, 0, np.minimum(6, np.maximum(0, (18 - 3 * xs) / 2)), where=xs <= 4, color="#bbf7d0", label="feasible region")
    ax.plot([4, 4], [0, 9], color=GREY, lw=1)
    ax.plot(xs, [6] * len(xs), color=GREY, lw=1)
    ax.plot(xs, (18 - 3 * xs) / 2, color=GREY, lw=1)
    ax.text(4.1, 6.5, "x₁ ≤ 4", color=GREY)
    ax.text(0.2, 6.2, "2x₂ ≤ 12", color=GREY)
    ax.text(5.0, 1.0, "3x₁ + 2x₂ ≤ 18", color=GREY)
    for k in (15, 25, 36):
        ax.plot(xs, (k - 3 * xs) / 5, "--", color=ORANGE, lw=1)
        ax.text(0.05, k / 5 + 0.1, f"3x₁+5x₂={k}", color=ORANGE, fontsize=8)
    # vertices visited by the simplex method
    path = []
    for T, basis in history:
        pt = [0.0, 0.0]
        for i, bv in enumerate(basis):
            if bv < 2:
                pt[bv] = T[i][-1]
        path.append(pt)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], "o-", color=GREEN, lw=2, label=f"simplex path ({len(path) - 1} pivots)")
    ax.plot(*x, "*", ms=16, color="black", label=f"optimum x = ({x[0]:g}, {x[1]:g}), z = {z:g}")
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 9)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("Maximise 3x₁ + 5x₂: the simplex walks along corners")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "simplex.png")


if __name__ == "__main__":
    demo_eigen()
    demo_svd()
    demo_optimizers()
    demo_least_squares()
    demo_pca()
    demo_simplex()
