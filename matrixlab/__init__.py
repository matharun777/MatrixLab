"""MatrixLab - linear algebra and optimization from scratch."""
from .matrix import Matrix, dot, gram_schmidt, linearly_independent, norm, project
from .optimize import (fit_polynomial, golden_section, gradient_descent, lagrange_quadratic,
                       least_squares, newton, simplex)
from .pca import pca

__all__ = ["Matrix", "dot", "norm", "project", "gram_schmidt", "linearly_independent",
           "golden_section", "gradient_descent", "newton", "least_squares", "fit_polynomial",
           "simplex", "lagrange_quadratic", "pca"]
