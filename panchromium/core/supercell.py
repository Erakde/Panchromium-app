# SPDX-License-Identifier: MIT
"""Build a (na,nb,nc) grid of cells as flat numpy arrays, plus a padding shell for neighbour searches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .structure import Structure


@dataclass
class AtomSet:
    cart: np.ndarray           # (M,3) Å
    frac: np.ndarray           # (M,3) in grid units (0..n)
    symbols: np.ndarray        # (M,) '<U2'
    labels: np.ndarray         # (M,)
    origin: np.ndarray         # (M,) index into the unit-cell atom list
    core: np.ndarray           # (M,) bool: lies inside the displayed grid box


def build_supercell(s: Structure, grid=(1, 1, 1), boundary: bool = True, pad: int = 1,
                    tol: float = 1e-3, start=(0, 0, 0)) -> AtomSet:
    """All atoms of cells start-pad .. start+n+pad-1. `core` marks those inside the grid box.

    boundary=True keeps atoms on the far faces too (frac == n), i.e. the box is closed
    on every side, so a unit cell looks complete.
    """
    rng = [np.arange(o - pad, o + n + pad) for o, n in zip(start, grid)]
    shifts = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    n_at = len(s.frac)
    frac = (s.frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    origin = np.tile(np.arange(n_at), len(shifts))
    lo = np.array(start, float)
    hi = lo + np.array(grid, float) + (tol if boundary else -tol)
    core = np.all((frac >= lo - tol) & (frac <= hi), axis=1)
    return AtomSet(frac @ s.lattice, frac, np.array(s.symbols)[origin], np.array(s.labels)[origin],
                   origin, core)


def subset(a: AtomSet, mask: np.ndarray) -> AtomSet:
    return AtomSet(a.cart[mask], a.frac[mask], a.symbols[mask], a.labels[mask], a.origin[mask], a.core[mask])
