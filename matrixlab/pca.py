"""Principal Component Analysis using our own eigen solver."""
from __future__ import annotations

from .matrix import Matrix


def covariance(data):
    """data: list of samples (rows). Returns the sample covariance matrix (n-1 in the denominator)."""
    n, d = len(data), len(data[0])
    means = [sum(r[j] for r in data) / n for j in range(d)]
    centred = [[r[j] - means[j] for j in range(d)] for r in data]
    C = Matrix(centred)
    return (C.T @ C) * (1.0 / (n - 1)), means, centred


def pca(data, k=2):
    """
    1. centre the data   2. covariance matrix   3. eigenvalues/vectors (symmetric -> real, orthogonal)
    4. project onto the top-k eigenvectors.
    Returns components, explained variance ratio, and the projected data.
    """
    cov, means, centred = covariance(data)
    vals = cov.eigenvalues()
    vals = sorted((v.real if isinstance(v, complex) else v for v in vals), reverse=True)
    comps = []
    for lam in vals[:k]:
        v = cov.eigenvector(lam)
        for prev in comps:                                    # keep them orthogonal if eigenvalues repeat
            proj = sum(a * b for a, b in zip(prev, v))
            v = [a - proj * b for a, b in zip(v, prev)]
        length = sum(a * a for a in v) ** 0.5
        comps.append([a / length for a in v])
    total = sum(vals)
    explained = [v / total for v in vals[:k]] if total else [0.0] * k
    projected = [[sum(a * b for a, b in zip(row, comp)) for comp in comps] for row in centred]
    return {"components": comps, "eigenvalues": vals, "explained": explained, "projected": projected, "means": means}
