"""State quadrature, evaluation measure and periodic policy-value solver."""

import numpy as np
from numpy.polynomial.legendre import leggauss

BETA = 2.0


def grid(size):
    return -np.pi + 2 * np.pi * np.arange(size) / size


def state_rule(panels, order):
    edges = np.linspace(-4, 4, panels + 1)
    z, w = leggauss(order)
    h = edges[1] - edges[0]
    x = (edges[:-1, None] + (z + 1) * h / 2).ravel()
    weights = np.tile(w * h / 2, panels) * np.exp(-1 / (16 - x * x))
    return x, weights / weights.sum()


def rho_rule(order=64):
    z, w = leggauss(order)
    return z, w / 2


def periodic_value(drift, forcing):
    """Cyclic tridiagonal solve of (beta - drift D - D2/2) u = forcing."""
    size = len(drift)
    dx = 2 * np.pi / size
    lo = -0.5 / dx**2 + drift / (2 * dx)
    hi = -0.5 / dx**2 - drift / (2 * dx)
    diag = BETA + 1 / dx**2
    lo_l, hi_l = lo.tolist(), hi.tolist()
    r0, r1, r2 = list(forcing), [0.0] * size, [0.0] * size
    r1[0] = r2[-1] = 1.0
    r0[0], r1[0] = r0[0] / diag, r1[0] / diag
    c = [0.0] * size
    c[0] = hi_l[0] / diag
    for j in range(1, size):
        den = diag - lo_l[j] * c[j - 1]
        c[j] = hi_l[j] / den
        r0[j] = (r0[j] - lo_l[j] * r0[j - 1]) / den
        r1[j] = (r1[j] - lo_l[j] * r1[j - 1]) / den
        r2[j] = (r2[j] - lo_l[j] * r2[j - 1]) / den
    for j in range(size - 2, -1, -1):
        r0[j] -= c[j] * r0[j + 1]
        r1[j] -= c[j] * r1[j + 1]
        r2[j] -= c[j] * r2[j + 1]
    r0, r1, r2 = np.array(r0), np.array(r1), np.array(r2)
    small = np.array([[1 + lo[0] * r1[-1], lo[0] * r2[-1]], [hi[-1] * r1[0], 1 + hi[-1] * r2[0]]])
    coeff = np.linalg.solve(small, [lo[0] * r0[-1], hi[-1] * r0[0]])
    value = r0 - coeff[0] * r1 - coeff[1] * r2
    residual = diag * value + lo * np.roll(value, 1) + hi * np.roll(value, -1) - forcing
    assert np.max(abs(residual)) < 2e-7 * max(1.0, np.max(abs(forcing)))
    return value
