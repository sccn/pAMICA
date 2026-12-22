"""Iteration-schedule gates shared by every pamica backend (issue #335).

The Fortran reference counts its iterations from 1 (``iter = 1`` before the main
loop, amica15.f90:949) and states every schedule against that counter:
``iter .ge. newt_start`` switches Newton on, ``iter == rejstart`` fires the
first rejection, ``mod(iter, writestep) == 0`` writes a checkpoint. pamica's fit
loops count from 0 (``for it in range(max_iter)``), and that 0-based index is
public (``iteration``, the ``mir_history_`` entries, log lines), so it stays as
it is. Every gate instead converts it through :func:`reference_iteration` here,
in one place, so the three backends cannot drift apart and no gate can compare
the 0-based index with a 1-based setting again: the Newton switch did exactly
that until issue #335, and started one iteration late in all three backends.

The two likelihood comparisons those loops act on, the decrease that lowers the
learning rate and the small gain behind ``min_dll``, are decided here too, with
the float32 tolerance of issue #362 (:func:`is_ll_decrease`,
:func:`is_small_gain`).

Only the *decisions* live here: each backend still runs its own loop and calls
these predicates with its own counters (``.rules/backend_parity.md``). So does
the validation of the settings they read (:func:`validate_iteration_setting`),
which every backend constructor calls so the three reject the same values with
the same message.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence

# The reference steps A only when ``mod(iter, share_iter) > 5`` once
# ``iter >= share_start`` (amica15.f90:1803), so it holds A on the 6 iterations
# whose remainder is 0 to 5 in every cycle.
_SHARE_FREEZE_LAST_REMAINDER = 5
# The smallest ``share_iter`` that leaves A an update in every cycle.
SHARE_ITER_MIN = _SHARE_FREEZE_LAST_REMAINDER + 2

# float32 machine epsilon, 2**-23 (``numpy.finfo(numpy.float32).eps``).
_FLOAT32_EPS = 2.0**-23
# The default ``float32_ll_tol``: how far, relative to ``max(1, |LL|)``, a
# float32 log-likelihood may fall before it counts as a decrease (issue #362,
# ADR 0009, which records the measurements behind the factor of 8).
FLOAT32_LL_TOL = 8 * _FLOAT32_EPS


def reference_iteration(index: int) -> int:
    """The reference's 1-based iteration number of a 0-based loop index."""
    return index + 1


def validate_iteration_setting(
    name: str, value: object, minimum: int, why: str = ""
) -> None:
    """Raise ``ValueError`` unless ``value`` is an integer of at least ``minimum``.

    For the settings that name an iteration or an interval (``newt_start``,
    ``rejstart``, ``restartiter``, ``maxrestarts``, ``histstep``,
    ``scalestep``, ``share_iter``): an integer in
    the ``numbers.Integral`` sense, so numpy integers qualify, while ``bool``
    (which subclasses ``int``) and floats are rejected rather than coerced, as
    :func:`pamica.rank.validate_pca_reduction` does for ``pcakeep``. ``why``,
    when given, is appended to the message to say what a smaller value would do.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or value < minimum
    ):
        reason = f": {why}" if why else ""
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {value!r}{reason}"
        )


def validate_share_iter(value: object, name: str = "share_iter") -> None:
    """Raise ``ValueError`` unless the A-freeze cycle leaves A room to move.

    Every backend validates it whether or not ``share_comps`` is on, because
    the freeze it sets (:func:`share_freeze`) applies either way, from
    ``share_start`` on, and whether a fit reaches ``share_start`` is not known
    at construction. ``name`` is how the message names the keyword: the NumPy
    backend takes both ``share_int`` and ``share_iter`` and names both.
    """
    validate_iteration_setting(
        name,
        value,
        SHARE_ITER_MIN,
        why=(
            f"below {SHARE_ITER_MIN}, every iteration's remainder is "
            f"{_SHARE_FREEZE_LAST_REMAINDER} or less, so the reference's A-freeze "
            "(amica15.f90:1803), which applies whether or not share_comps is "
            "on, would hold the mixing matrix permanently from share_start on"
        ),
    )


def validate_share_start(value: object) -> None:
    """Raise ``ValueError`` unless ``share_start`` is an integer of at least 1.

    Validated whether or not ``share_comps`` is on, for the same reason as
    :func:`validate_share_iter`: the A-freeze reads it on every fit, and
    ``share_start=0`` would hold A from the very first iteration. Checked
    with the plain message of the other iteration settings.
    """
    validate_iteration_setting("share_start", value, 1)


def _check_interval(where: str, name: str, interval: int) -> None:
    # A modulo by a non-positive interval is a bare ZeroDivisionError (0) or a
    # silently wrong cadence (negative). The constructors validate the settings
    # that reach these helpers; this is the backstop for one that did not.
    if interval < 1:
        raise ValueError(
            f"{where}: {name} must be >= 1 (a schedule interval), got {interval!r}"
        )


def newton_active(do_newton: bool, index: int, newt_start: int) -> bool:
    """Whether this iteration takes the Newton step (``iter .ge. newt_start``,
    amica15.f90:1498/1651/1666/1719/1739/1804).

    ``newt_start`` counts from 1, as the reference's does: ``newt_start=50``
    takes the first Newton step on the 50th iteration, and ``newt_start=1`` on
    the first. ``newt_start=0`` fits exactly as ``1`` does: Newton is active
    from the first iteration either way, and the two differ only in gates that
    cannot act on iteration 1 (:func:`newton_switches_on` clears a decrease
    counter that is still 0 there, and no ``maxdecs`` ratchet can precede the
    first likelihood comparison).
    """
    return do_newton and reference_iteration(index) >= newt_start


def newton_switches_on(do_newton: bool, index: int, newt_start: int) -> bool:
    """Whether this is the iteration Newton switches on, where the reference
    clears the likelihood-decrease counter (``iter == newt_start``,
    amica15.f90:1099-1102)."""
    return do_newton and reference_iteration(index) == newt_start


def past_newton_start(index: int, newt_start: int) -> bool:
    """Whether a ``maxdecs`` ratchet on this iteration also tightens the rho-rate
    ceiling and, under Newton, ``newtrate`` (``iter > newt_start``,
    amica15.f90:1067/1070). The rho-rate half applies whether or not Newton is
    on; callers add ``do_newton`` for the ``newtrate`` half."""
    return reference_iteration(index) > newt_start


def rejection_due(
    do_reject: bool, index: int, rejstart: int, rejint: int, numrej: int, maxrej: int
) -> bool:
    """Whether outlier rejection fires after this iteration's update
    (amica15.f90:1136).

    The ``max(1, ...)`` clamp is the reference's: without it, a non-negative
    modulo would make ``iter - rejstart`` hit 0 before ``rejstart`` and fire
    early. The ``iter == rejstart`` arm fires regardless of ``numrej``, as in
    the reference.
    """
    if not do_reject or maxrej <= 0:
        return False
    itf = reference_iteration(index)
    return itf == rejstart or (max(1, itf - rejstart) % rejint == 0 and numrej < maxrej)


def periodic_due(index: int, start: int, interval: int) -> bool:
    """Whether a schedule that runs every ``interval`` iterations from ``start``
    fires on this iteration: the share-merge pass (``iter .ge. share_start``
    and ``mod(iter - share_start, share_iter) == 0``, amica15.f90:1856), and the
    extended-Infomax kurtosis switch on its ``kurt_start``/``kurt_int`` schedule
    (a pamica port with no runnable reference, whose ``do_choose_pdfs`` is dead
    code, so it reads the same way)."""
    _check_interval("periodic_due", "interval", interval)
    itf = reference_iteration(index)
    return itf >= start and (itf - start) % interval == 0


def share_freeze(index: int, share_start: int, share_iter: int) -> bool:
    """Whether the reference holds the mixing-matrix update on this iteration:
    once ``iter >= share_start``, every iteration with
    ``mod(iter, share_iter) <= 5`` (amica15.f90:1803, ``update_A .and.
    ((iter < share_start) .or. (mod(iter,share_iter) > 5))``).

    The reference never checks ``share_comps`` here, so the freeze applies to
    every fit, one model or several, sharing on or off (issue #345): with the
    defaults ``share_start = share_iter = 100``, iterations 100-105, 200-205,
    and so on. Inside the same branch the reference also ramps ``lrate`` and
    resets the working ``rholrate`` to its ceiling, so a frozen iteration does
    neither. The remainder is taken of ``iter`` itself, not of
    ``iter - share_start``, so the window starts on the share-merge iteration
    (:func:`periodic_due`) only when ``share_start`` is a multiple of
    ``share_iter``, as with the defaults; that is the reference's arithmetic,
    applied as is. ``share_iter`` below :data:`SHARE_ITER_MIN` would never
    update A again (:func:`validate_share_iter`).
    """
    _check_interval("share_freeze", "share_iter", share_iter)
    itf = reference_iteration(index)
    return itf >= share_start and itf % share_iter <= _SHARE_FREEZE_LAST_REMAINDER


def every(index: int, step: int) -> bool:
    """Whether a ``mod(iter, step) == 0`` cadence fires on this iteration
    (``writestep``/``histstep``, amica15.f90:1124/1130; also pamica's
    ``scalestep``, which the reference parses but never reads): the first time
    at iteration ``step``, not after the first iteration."""
    _check_interval("every", "step", step)
    return reference_iteration(index) % step == 0


def within_restart_window(index: int, restartiter: int) -> bool:
    """Whether a non-finite likelihood on this iteration may still restart from
    a fresh draw (``iter .le. restartiter``, amica15.f90:1022): the first
    ``restartiter`` iterations, so ``restartiter=0`` disables the recovery."""
    return reference_iteration(index) <= restartiter


def validate_float32_ll_tol(value: object) -> None:
    """Raise ``ValueError`` unless ``float32_ll_tol`` is a finite real number of
    at least 0. A NaN would make every comparison in :func:`is_ll_decrease`
    false and an infinite value would do the same, so either would silently
    switch off the likelihood-decrease response."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"float32_ll_tol must be a finite number >= 0, got {value!r} "
            "(0 counts every float32 log-likelihood decrease, as the "
            "reference's comparison does)"
        )


def is_ll_decrease(
    ll: float,
    prev_ll: float,
    *,
    is_float32: bool,
    float32_ll_tol: float = FLOAT32_LL_TOL,
) -> bool:
    """Whether the log-likelihood fell from ``prev_ll`` to ``ll``, for the
    learning-rate response (``LL(iter) < LL(iter-1)``, amica15.f90:1056).

    A float64 fit uses the reference's strict comparison and ignores
    ``float32_ll_tol``. A float32 fit counts a decrease only when it exceeds
    ``float32_ll_tol * max(1, |prev_ll|)``: once the gains per iteration fall
    below what a float32 log-likelihood resolves, its rounding error makes it
    step down as often as up, and halving ``lrate`` on each of those steps ends
    a long fit on the ``lrate`` floor (issue #362). ``float32_ll_tol=0`` is the
    strict comparison again.
    """
    if not is_float32:
        return ll < prev_ll
    return prev_ll - ll > float32_ll_tol * max(1.0, abs(prev_ll))


def is_small_gain(
    ll_history: Sequence[float],
    min_dll: float,
    *,
    is_float32: bool,
    float32_ll_tol: float = FLOAT32_LL_TOL,
) -> bool:
    """Whether the latest log-likelihood gain is below ``min_dll``, for the
    small-gain stop (``LL(iter) - LL(iter-1) < min_dll``,
    amica15.f90:1079). ``ll_history`` holds at least two values.

    A float64 fit uses the reference's one-iteration difference. In float32 that
    difference cannot show a gain below the tolerance of :func:`is_ll_decrease`
    (the default ``min_dll=1e-9`` is hundreds of times below one rounding step),
    so rounding alone could give ``maxincs`` non-gains in a row while the fit
    was still improving (issue #362). A float32 fit therefore measures a
    ``min_dll`` below the tolerance over the number of iterations in which it
    adds up to the tolerance, and reports no small gain until the history is
    that long. A decrease beyond the tolerance is a small gain at once, as in
    the reference. A ``min_dll`` at or above the tolerance, and any ``min_dll``
    under ``float32_ll_tol=0``, uses the one-iteration difference.
    """
    ll, prev_ll = ll_history[-1], ll_history[-2]
    tol = float32_ll_tol * max(1.0, abs(prev_ll)) if is_float32 else 0.0
    if not 0 < min_dll < tol:
        return ll - prev_ll < min_dll
    if prev_ll - ll > tol:
        return True
    span = math.ceil(tol / min_dll)
    return len(ll_history) > span and ll - ll_history[-1 - span] < tol
