"""The reference's preprocessing without sphering, shared by every array backend
(issue #328).

With ``do_sphere 0`` the reference still normalizes the data: it divides each
channel by its standard deviation (amica15.f90:516-526)::

    sldet = dble(0.0)
    do i = 1,nx
       if (Stmp(i,i) .gt. dble(0.0)) then
          S(i,i) = dble(1.0) / sqrt(Stmp(i,i))
          sldet = sldet + dble(0.5)*log(S(i,i))
       end if
    end do
    numeigs = nx

``Stmp`` is the data covariance divided by ``N``, computed after the mean is
subtracted, so with ``do_mean 0`` its diagonal holds the uncentered second
moments. The PyTorch, NumPy and MLX backends all take ``S`` and ``sldet`` from
:func:`variance_normalization`, so they cannot drift apart
(``.rules/backend_parity.md``).

``sldet`` is half of ``log|det S|``, which is ``sum(log(S(i,i)))``. pamica keeps
the reference's value. It is a constant added to every model's per-sample
log-likelihood, so it changes the reported likelihood and leaves the fitted
parameters alone.

The reference binary itself cannot run this branch: after it, amica15.f90:568
copies ``S`` into ``Stmp2``, which only the sphering branch allocates (:470).
See ``docs/guides/amica-differences.md``.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def variance_normalization(data: np.ndarray) -> Tuple[np.ndarray, float]:
    """The reference's ``do_sphere 0`` sphere and its likelihood term.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_samples)
        The data after mean removal, or the raw data with ``do_mean=False``.
        Its second moments are taken as they are, without centering.

    Returns
    -------
    sphere : ndarray, shape (n_channels, n_channels)
        Float64 ``diag(1 / sqrt(var_i))``, where ``var_i = sum_t x_it^2 / N``.
        Every dimension is kept (``numeigs = nx``). A channel without positive
        variance gets a zero row, as in the reference.
    sldet : float
        ``sum_i 0.5 * log(S(i,i))`` over the channels with positive variance.

    Notes
    -----
    A NaN variance fails the ``> 0`` test and also gives a zero row. Multiplying
    the NaN samples by zero leaves them NaN, so a fit on such data still ends
    as a degenerate one. One WARNING names the channels with a zero row.
    """
    data = np.asarray(data, dtype=np.float64)
    variances = np.einsum("ij,ij->i", data, data) / data.shape[1]
    positive = variances > 0.0
    scale = np.zeros_like(variances)
    scale[positive] = 1.0 / np.sqrt(variances[positive])
    if not positive.all():
        logger.warning(
            "do_sphere=False: channel(s) %s (0-based) have zero or NaN variance "
            "and are scaled by zero, as in the reference. Consider dropping them "
            "before fitting.",
            np.flatnonzero(~positive).tolist(),
        )
    return np.diag(scale), float(np.sum(0.5 * np.log(scale[positive])))
