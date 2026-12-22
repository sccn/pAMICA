"""Start the reference binary from a pamica state.

The reference reads an initial state from its ``load_*`` files. This module
writes a pamica state in that format, so both sides can run from the same
starting point: the shared-start comparison of ``python -m pamica.validate``
(issue #359) and the test suite's seeded oracle (``pamica/tests/native_oracle.py``).

Reference facts this relies on (``amica15.f90``):

* Layout: the reference mixing matrix ``A(nw, num_comps)`` holds source ``i`` of
  model ``h`` in column ``comp_list(i, h)``. pamica stores one component per
  row (issue #334, ADR 0007), so the reference ``A`` is pamica's stored ``A``
  transposed, merged ``comp_list`` or not.
* Every ``load_*`` file is a raw little-endian float64 array in column-major
  order under ``indir``. A loaded ``A`` is used as is (no normalization,
  :793-800), unlike a drawn one (:818-819).
* ``load_sphere`` is not used: its load path dereferences an unallocated
  temporary and crashes (``.context/issue-24/findings.md``). The binary computes
  its own sphere, the same symmetric zero-phase component analysis (ZCA) sphere
  pamica builds from the same data.
* ``load_comp_list`` reads the file named ``c``, not ``comp_list`` (:831, a
  reference bug), so a comp_list seed and a ``c`` seed cannot be combined. With
  ``comp_list`` given, :func:`write_seed_files` writes it to ``c`` and leaves
  the bias at the binary's own zero initialization, which requires a zero ``c``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class SeedState:
    """A model state in the reference's layout, ready for the ``load_*`` files.

    ``A`` is ``(nw, num_comps)`` with source ``i`` of model ``h`` in column
    ``comp_list[i, h]``; ``mu``/``sbeta``/``rho``/``alpha`` are
    ``(num_mix, num_comps)``, ``gm`` is ``(num_models,)``, ``c`` is
    ``(nw, num_models)`` and ``mean`` is ``(nx,)``. ``comp_list`` is 0-based
    ``(nw, num_models)``; ``None`` means the reference's default
    ``comp_list(i, h) = (h-1)*nw + i``.
    """

    A: np.ndarray
    mean: np.ndarray
    mu: np.ndarray
    sbeta: np.ndarray
    rho: np.ndarray
    alpha: np.ndarray
    gm: np.ndarray
    c: np.ndarray
    comp_list: Optional[np.ndarray] = None


def reference_mixing(A_stored: np.ndarray) -> np.ndarray:
    """pamica's stored component-row ``A`` in the reference layout
    ``(nw, num_comps)``: its transpose (issue #334), for any ``comp_list``."""
    return np.ascontiguousarray(np.asarray(A_stored).T)


def seed_from_torch(model) -> SeedState:
    """The reference-layout state of an initialized (or fitted) ``AMICATorchNG``.

    ``comp_list`` is left at the reference's default; pass a merged one with
    ``dataclasses.replace`` (the ``load_comp_list`` path, which needs ``c == 0``).
    """
    return SeedState(
        A=reference_mixing(model.A.cpu().numpy()),
        mean=model.mean.cpu().numpy().reshape(-1),
        mu=model.mu.cpu().numpy(),
        sbeta=model.beta.cpu().numpy(),
        rho=model.rho.cpu().numpy(),
        alpha=model.alpha.cpu().numpy(),
        gm=model.gm.cpu().numpy(),
        c=model.c.cpu().numpy(),
    )


def _write_f64(path: Path, arr: np.ndarray) -> None:
    np.asarray(arr, dtype="<f8").flatten(order="F").tofile(path)


def write_seed_files(state: SeedState, indir: Path) -> dict[str, int]:
    """Write ``state`` into the existing directory ``indir`` and return the
    ``load_*`` settings that make the binary read it (the caller sets ``indir``).

    Raises ``ValueError`` for a rank-reduced state, or for a ``comp_list``
    together with a nonzero ``c`` (see the module docstring).
    """
    nw = state.A.shape[0]
    num_models = state.gm.shape[0]
    if state.mean.shape[0] != nw:
        raise ValueError("seeded reference runs are full rank (nx == nw) only")
    if state.comp_list is not None and np.any(state.c != 0.0):
        raise ValueError(
            "load_comp_list reads the file 'c' (amica15.f90:831), so a "
            "comp_list seed needs c == 0 (the binary's own initialization)"
        )

    for name in ("A", "mean", "mu", "sbeta", "rho", "alpha", "gm"):
        _write_f64(indir / name, getattr(state, name))
    if state.comp_list is None:
        _write_f64(indir / "c", state.c)
    else:
        # Integer comp_list, 1-based, in a record of 2*nbyte*nw*num_models bytes.
        rec = np.zeros(2 * nw * num_models, dtype="<i4")
        rec[: nw * num_models] = (state.comp_list + 1).flatten(order="F")
        rec.tofile(indir / "c")
    return {
        "load_mean": 1,
        "load_sphere": 0,
        "load_A": 1,
        "load_mu": 1,
        "load_beta": 1,
        "load_rho": 1,
        "load_alpha": 1,
        "load_gm": 1,
        "load_c": int(state.comp_list is None),
        "load_comp_list": int(state.comp_list is not None),
    }
