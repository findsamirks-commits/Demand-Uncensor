"""Nelder-Mead simplex optimizer in NumPy for unconstrained parameter estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class OptimizeResult:
    """Compact optimization summary."""

    x: np.ndarray
    fun: float
    nit: int
    nfev: int
    converged: bool


def nelder_mead(
    fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    step: np.ndarray | float = 0.25,
    max_iter: int = 400,
    x_tol: float = 1e-6,
    f_tol: float = 1e-6,
) -> OptimizeResult:
    """Minimize a scalar objective `fn(x)` using standard Nelder-Mead simplex reflection."""
    start = np.asarray(x0, dtype=np.float64).ravel()
    dim = start.size
    steps = np.broadcast_to(np.asarray(step, dtype=np.float64), (dim,)).copy()

    simplex = np.empty((dim + 1, dim), dtype=np.float64)
    simplex[0] = start
    for idx in range(dim):
        vertex = start.copy()
        delta = steps[idx] if abs(steps[idx]) > 1e-8 else 0.25
        vertex[idx] += delta
        simplex[idx + 1] = vertex

    values = np.array([float(fn(v)) for v in simplex], dtype=np.float64)
    nfev = dim + 1

    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    converged = False
    nit = 0

    for nit in range(1, max_iter + 1):
        order = np.argsort(values)
        simplex = simplex[order]
        values = values[order]

        x_span = np.max(np.abs(simplex[1:] - simplex[0]))
        f_span = float(np.max(np.abs(values[1:] - values[0])))
        if x_span <= x_tol and f_span <= f_tol:
            converged = True
            break

        centroid = np.mean(simplex[:-1], axis=0)
        x_reflect = centroid + alpha * (centroid - simplex[-1])
        f_reflect = float(fn(x_reflect))
        nfev += 1

        if values[0] <= f_reflect < values[-2]:
            simplex[-1] = x_reflect
            values[-1] = f_reflect
            continue

        if f_reflect < values[0]:
            x_expand = centroid + gamma * (x_reflect - centroid)
            f_expand = float(fn(x_expand))
            nfev += 1
            if f_expand < f_reflect:
                simplex[-1] = x_expand
                values[-1] = f_expand
            else:
                simplex[-1] = x_reflect
                values[-1] = f_reflect
            continue

        if f_reflect < values[-1]:
            x_contract = centroid + rho * (x_reflect - centroid)
            f_contract = float(fn(x_contract))
            nfev += 1
            if f_contract <= f_reflect:
                simplex[-1] = x_contract
                values[-1] = f_contract
                continue
        else:
            x_contract = centroid + rho * (simplex[-1] - centroid)
            f_contract = float(fn(x_contract))
            nfev += 1
            if f_contract < values[-1]:
                simplex[-1] = x_contract
                values[-1] = f_contract
                continue

        # Shrink all non-best vertices toward simplex[0].
        for i in range(1, dim + 1):
            simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
            values[i] = float(fn(simplex[i]))
            nfev += 1

    order = np.argsort(values)
    return OptimizeResult(
        x=simplex[order[0]].copy(),
        fun=float(values[order[0]]),
        nit=nit,
        nfev=nfev,
        converged=converged,
    )
