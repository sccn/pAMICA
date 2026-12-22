"""Where a fit starts, shared by every array backend: the reference's drawn or
fixed initial parameters, a warm start from a saved state, and the checkpoint
files that hold such a state.

Initial mixing matrix (issue #341, epic #324 Phase 12)
------------------------------------------------------

The reference draws each model's ``nw x nw`` block of ``A`` uniformly around
zero, sets the block's diagonal to one and divides every component by its
Euclidean norm (amica15.f90:805-823); its restart after a non-finite likelihood
redraws the same way (:1026-1044). With ``fix_init`` it starts from the
identity instead, whose components already have unit norm. A loaded ``A``
(``load_A``, :793-802) is used as is, without normalization.

Every array backend (PyTorch, NumPy, MLX) draws its initial ``A`` here, in
float64, so the three agree bit for bit (MLX casts the result to float32), and
each draws from its NumPy generator in the order it always did: one ``n x n``
uniform block per model, before ``mu`` and ``beta``. A backend that honors a
supplied ``A`` (the NumPy backend initializes a parameter only while it is
``None``) never calls this for it, so a supplied ``A`` is not normalized either.

The draw itself cannot match the reference's: the binary draws from gfortran's
``random_number``, pamica from ``numpy.random.RandomState``. Both fill component
``i`` from the ``i``-th run of ``n`` values in the stream (the reference's
``Wtmp`` is column-major and its columns are components; pamica's draw is
row-major and its rows are components, ADR 0007).

Fixed start, warm start and checkpoints (issue #312)
----------------------------------------------------
``fix_init`` is the reference's deterministic start (amica15.f90:747-810): the
identity for every model's ``A``, evenly spaced ``mu`` and unit ``beta``, with
nothing drawn (:func:`initial_mixing`, :func:`initial_mu`, :func:`initial_beta`).

``fit(init_state=...)`` starts a new optimization from the parameters of an
earlier fit, as the reference's ``load_*`` keywords do from a run's output
files: the iteration count, schedules, learning rates and histories all start
over, and the data are centered and sphered afresh. :func:`load_init_state`
reads the state and :func:`warm_start_params` checks it against the new fit.

``fit(checkpoint_dir=..., writestep=N)`` writes such a state every ``N``
iterations (:func:`prepare_checkpoint_dir`, :func:`write_checkpoint`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import numpy as np

from . import schedule
from .component_layout import rows_from_legacy_columns

logger = logging.getLogger(__name__)

# The reference's off-diagonal draw is 0.01 * (0.5 - u), u uniform on [0, 1):
# every off-diagonal entry of a block lies in (-0.005, 0.005] before the
# normalization (amica15.f90:814).
OFF_DIAGONAL_SCALE = 0.01


def draw_initial_block(rng: np.random.RandomState, n: int) -> np.ndarray:
    """One model's ``n x n`` block before normalization.

    ``0.01 * (0.5 - u)`` from one ``rng.rand(n, n)`` call, with the diagonal
    then set to exactly one (amica15.f90:812-816). Row ``i`` is component ``i``.
    """
    block = OFF_DIAGONAL_SCALE * (0.5 - rng.rand(n, n))
    block[np.diag_indices(n)] = 1.0
    return block


def normalize_components(block: np.ndarray) -> np.ndarray:
    """``block`` with every row (component) divided by its Euclidean norm,
    ``A(:,k) / sqrt(sum(A(:,k)*A(:,k)))`` in the reference (amica15.f90:818-819).

    The reference has no zero-norm guard here, and needs none: a block from
    :func:`draw_initial_block` has a unit diagonal, so every norm is at least 1.
    A direct call on any other block could still divide by a zero or
    non-finite norm, so that raises instead of returning NaN rows; it cannot
    happen on the reference's path, so the arithmetic there is unchanged.

    Raises
    ------
    ValueError
        If a row's norm is zero or not finite.
    """
    norm = np.sqrt(np.sum(block * block, axis=1))
    bad = np.flatnonzero(~(np.isfinite(norm) & (norm > 0)))
    if bad.size:
        raise ValueError(
            f"cannot normalize component row(s) {bad.tolist()}: their norm is "
            "zero or not finite"
        )
    return block / norm[:, None]


def initial_mixing(
    rng: np.random.RandomState, n: int, n_models: int, *, fix_init: bool = False
) -> np.ndarray:
    """The initial component-row ``A`` of shape ``(n_models * n, n)``.

    Model ``h``'s block is rows ``h*n`` to ``(h+1)*n - 1``, the default
    ``comp_list``. For each model in turn (amica15.f90:805-823): with
    ``fix_init`` the identity, drawing nothing; otherwise
    :func:`draw_initial_block` normalized by :func:`normalize_components`.

    Parameters
    ----------
    rng : numpy.random.RandomState
        The generator to draw from; it advances by ``n * n`` values per model
        (none with ``fix_init``).
    n : int
        Components per model (the kept channel count).
    n_models : int
        Number of models.
    fix_init : bool, default False
        Start every model from the identity, as the reference's ``fix_init``.

    Returns
    -------
    ndarray of shape (n_models * n, n), float64
        Every row has unit norm.
    """
    A = np.zeros((n_models * n, n))
    for h in range(n_models):
        rows = slice(h * n, (h + 1) * n)
        if fix_init:
            A[rows, :] = np.eye(n)
        else:
            A[rows, :] = normalize_components(draw_initial_block(rng, n))
    return A


def initial_mu(
    rng: np.random.RandomState, n_mix: int, n_comps: int, *, fix_init: bool = False
) -> np.ndarray:
    """The initial mixture locations ``mu``, shape ``(n_mix, n_comps)``.

    Drawn: ``linspace(-1, 1, n_mix)`` plus a uniform jitter of up to 0.05, one
    ``rng.rand(n_mix)`` call per component. With ``fix_init``, the reference's
    values with no jitter and no draw, ``j - 1 - (n_mix - 1) / 2`` for
    ``j = 1..n_mix`` (amica15.f90:748-752). The two spacings are the same for
    the default ``n_mix=3``.
    """
    mu = np.zeros((n_mix, n_comps))
    if fix_init:
        mu[:] = (np.arange(n_mix) - (n_mix - 1) / 2.0)[:, None]
        return mu
    for k in range(n_comps):
        mu[:, k] = np.linspace(-1, 1, n_mix)
        mu[:, k] += 0.05 * (1 - 2 * rng.rand(n_mix))
    return mu


def initial_beta(
    rng: np.random.RandomState, n_mix: int, n_comps: int, *, fix_init: bool = False
) -> np.ndarray:
    """The initial mixture scales ``beta`` (Fortran ``sbeta``), shape
    ``(n_mix, n_comps)``: ones, plus ``0.1 * (0.5 - u)`` from one
    ``rng.rand(n_mix, n_comps)`` call unless ``fix_init``
    (amica15.f90:766-772)."""
    beta = np.ones((n_mix, n_comps))
    if not fix_init:
        beta += 0.1 * (0.5 - rng.rand(n_mix, n_comps))
    return beta


def validate_fix_init(
    fix_init: bool, *, n_models: int, n_restarts: int, owner: str
) -> None:
    """Refuse or flag the settings a deterministic start defeats.

    ``fix_init`` draws nothing, so best-of-N restarts would repeat one fit
    ``n_restarts`` times (``ValueError``), and several models start as copies of
    each other and receive identical updates, so they stay copies: a WARNING,
    since the reference runs that configuration too.
    """
    if not fix_init:
        return
    if n_restarts > 1:
        raise ValueError(
            f"{owner}: fix_init=True starts every fit from the same point, so "
            f"n_restarts={n_restarts} would repeat one fit; use n_restarts=1, or "
            "fix_init=False to search over seeds"
        )
    if n_models > 1:
        logger.warning(
            "%s: fix_init=True starts all %d models from the same parameters, so "
            "they receive the same updates and stay identical; use "
            "fix_init=False to fit distinct models.",
            owner,
            n_models,
        )


def validate_supplied_mixing(
    A: np.ndarray, shape: tuple, comp_list: np.ndarray, *, owner: str
) -> None:
    """Refuse an initial ``A`` that a fit could not start from.

    A backend that honors a supplied initial ``A`` uses it as is, like the
    reference's loaded ``A`` (amica15.f90:793-802), so it is checked here
    instead: at fit start, with a message naming the problem, rather than as
    a ``LinAlgError`` or a non-finite likelihood deep in the fit.

    Parameters
    ----------
    A : array_like
        The supplied initial mixing matrix, one component per row.
    shape : tuple of int
        The shape the fit needs, ``(n_comps, n)``.
    comp_list : ndarray of int, shape (n, n_models)
        The component each source of each model uses; model ``h``'s block is
        ``A[comp_list[:, h], :]``.
    owner : str
        The class name the messages name.

    Raises
    ------
    ValueError
        If ``A`` has the wrong shape, holds a non-finite entry, or a model's
        block is numerically singular (``numpy.linalg.matrix_rank`` below its
        size), so that its unmixing matrix cannot be computed.
    """
    A = np.asarray(A)
    if A.shape != tuple(shape):
        raise ValueError(
            f"{owner}: the supplied initial A has shape {A.shape}, expected "
            f"{tuple(shape)}: one row per component, each as long as the kept "
            "channel count (a mixing matrix stored with components as columns "
            "must be transposed)"
        )
    bad_rows = np.flatnonzero(~np.isfinite(A).all(axis=1))
    if bad_rows.size:
        raise ValueError(
            f"{owner}: the supplied initial A has non-finite entries in "
            f"component row(s) {bad_rows.tolist()}"
        )
    n = comp_list.shape[0]
    for h in range(comp_list.shape[1]):
        rank = int(np.linalg.matrix_rank(A[comp_list[:, h], :]))
        if rank < n:
            raise ValueError(
                f"{owner}: model {h}'s block of the supplied initial A (component "
                f"rows {comp_list[:, h].tolist()}) is numerically singular "
                f"(rank {rank} of {n}), so its unmixing matrix cannot be computed"
            )


# ---------------------------------------------------------------------------
# Warm start (issue #312)
# ---------------------------------------------------------------------------

# How each backend's state_dict stores A, by (backend, format_version). The
# column layouts predate issue #334 and are converted (pamica.component_layout).
_ROW_LAYOUTS = frozenset({("torch", 4), ("mlx", 2), ("numpy", 1)})
_COLUMN_LAYOUTS = frozenset({("torch", 3), ("mlx", 1)})
# What a warm start restores (W follows from A), and the sphere it is checked
# against.
_WARM_START_PARAMS = (
    "A", "c", "gm", "alpha", "mu", "beta", "rho", "comp_list", "pdtype",
)  # fmt: skip
# Largest relative difference between two spheres that still counts as the same
# sphered space: far above float32 rounding, far below a change of recording.
_SPHERE_RTOL = 1e-3


def read_state_file(path: Path) -> dict:
    """The state in a ``.npz`` file (``AMICAMLXNG.save`` or an MLX checkpoint) or
    a ``torch.save`` file (``AMICA.save`` or a PyTorch checkpoint). MLX is not
    needed to read an MLX file."""
    if path.suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as data:
                raw = {name: data[name] for name in data.files}
            meta = {k: json.loads(raw.pop(k).item()) for k in ("config", "extra")}
            version = int(raw.pop("format_version"))
        except FileNotFoundError:
            raise
        except (
            KeyError, TypeError, ValueError, EOFError, OSError,
            zipfile.BadZipFile, zlib.error,
        ) as exc:  # fmt: skip
            raise ValueError(f"cannot read an AMICA state from {path}: {exc}") from exc
        return {"format_version": version, "params": raw, **meta}

    import torch  # deferred: only the PyTorch format needs it

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not hold an AMICA state")
    return state


def load_init_state(init_state: Any, *, n_restarts: int, owner: str) -> dict:
    """The state dict behind ``fit``'s ``init_state`` argument.

    ``init_state`` is a ``state_dict()`` from any array backend, or the path of a
    file that holds one: a checkpoint, an ``AMICA.save`` file or an
    ``AMICAMLXNG.save`` file. The contents are checked later, by
    :func:`warm_start_params`, once the data's rank is known.

    Raises
    ------
    TypeError
        If ``init_state`` is neither a dict nor a path.
    ValueError
        If the fit has ``n_restarts > 1``, whose restarts would all start from
        this one state, or the file or dict does not hold a ``state_dict()``.
    """
    if n_restarts > 1:
        raise ValueError(
            f"{owner}: init_state gives every restart the same starting point, so "
            f"n_restarts={n_restarts} would repeat one fit; use n_restarts=1"
        )
    if isinstance(init_state, (str, Path)):
        state = read_state_file(Path(init_state))
    elif isinstance(init_state, dict):
        state = init_state
    else:
        raise TypeError(
            f"{owner}: init_state must be a state_dict() or the path of a "
            f"checkpoint or saved model, got {type(init_state).__name__}"
        )
    if "wrapper" in state and isinstance(state.get("backend"), dict):
        state = state["backend"]  # an AMICA.save payload around the state
    sections = ("format_version", "config", "params")
    missing = [name for name in sections if name not in state]
    if missing:
        raise ValueError(
            f"{owner}: init_state is not a state_dict(): missing {missing}"
        )
    for name in ("config", "params"):
        if not isinstance(state[name], dict):
            raise ValueError(
                f"{owner}: init_state is not a state_dict(): its {name} is a "
                f"{type(state[name]).__name__}, not a dict"
            )
    return state


def _as_numpy(value: Any) -> np.ndarray:
    """An independent NumPy copy of a PyTorch, MLX or NumPy array."""
    if callable(getattr(value, "detach", None)):
        value = value.detach().cpu()
    return np.array(value)


def warm_start_params(
    state: dict,
    *,
    n: int,
    n_models: int,
    n_mix: int,
    n_comps: int,
    pdftype: int,
    sphere: np.ndarray,
    owner: str,
) -> dict[str, np.ndarray]:
    """The parameters a fit warm-starts from, checked against that fit.

    Parameters
    ----------
    state : dict
        From :func:`load_init_state`.
    n, n_models, n_mix, n_comps : int
        The new fit's kept channel count (after any rank reduction), models,
        mixture components per source, and rows of ``A``.
    pdftype : int
        The new fit's density family.
    sphere : ndarray
        The new fit's sphere, compared with the state's: ``A`` is expressed in
        the sphered space, so a different sphere is reported in a WARNING.
    owner : str
        The class name the messages name.

    Returns
    -------
    dict
        Independent NumPy copies of ``A``, ``c``, ``gm``, ``alpha``, ``mu``,
        ``beta``, ``rho`` (float64), ``comp_list`` and ``pdtype`` (int64).

    Raises
    ------
    ValueError
        If the state's format is unknown, a parameter or the sphere is missing
        or non-finite, a parameter has the wrong size, a model's block of ``A``
        is singular, or its sources were fitted with another density family.
    """
    version = state["format_version"]
    # Checked before the lookup below, where True and 1.0 would equal 1 and a
    # list would raise TypeError.
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(
            f"{owner}: init_state's format_version must be an integer, got {version!r}"
        )
    # Only a NumPy state names its backend; "dtype" is PyTorch-only.
    backend = state.get("backend") or ("torch" if "dtype" in state["config"] else "mlx")
    layout = (backend, version)
    if not isinstance(backend, str) or layout not in _ROW_LAYOUTS | _COLUMN_LAYOUTS:
        raise ValueError(
            f"{owner}: init_state has an unsupported format_version {version!r}"
        )
    saved = state["params"]
    missing = [k for k in (*_WARM_START_PARAMS, "sphere") if k not in saved]
    if missing:
        raise ValueError(f"{owner}: init_state is missing params {missing}")
    params = {name: _as_numpy(saved[name]) for name in _WARM_START_PARAMS}

    if params["comp_list"].ndim == 2 and params["mu"].ndim == 2:
        found = (*params["comp_list"].shape, params["mu"].shape[0])
        if found != (n, n_models, n_mix):
            raise ValueError(
                f"{owner}: init_state holds {found[0]} channel(s) after rank "
                f"reduction, {found[1]} model(s) and {found[2]} mixture "
                f"component(s) per source; this fit has {n}, {n_models} and {n_mix}"
            )
    if layout in _COLUMN_LAYOUTS:
        params["A"] = rows_from_legacy_columns(
            params["A"], params["comp_list"], owner="init_state"
        )
    per_comp = (n_mix, n_comps)
    shapes = {
        "A": (n_comps, n), "c": (n, n_models), "gm": (n_models,),
        "alpha": per_comp, "mu": per_comp, "beta": per_comp, "rho": per_comp,
        "comp_list": (n, n_models), "pdtype": (n, n_models),
    }  # fmt: skip
    for name, shape in shapes.items():
        value = params[name]
        if value.shape != shape:
            raise ValueError(
                f"{owner}: init_state's {name} has shape {value.shape}, expected {shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"{owner}: init_state's {name} has non-finite values")
        if name in ("comp_list", "pdtype"):
            if not np.issubdtype(value.dtype, np.integer):
                raise ValueError(
                    f"{owner}: init_state's {name} has dtype {value.dtype}, "
                    "expected integers"
                )
            params[name] = value.astype(np.int64)
        else:
            params[name] = value.astype(np.float64)

    comp_list = params["comp_list"]
    if comp_list.min() < 0 or comp_list.max() >= n_comps:
        raise ValueError(
            f"{owner}: init_state's comp_list holds ids outside [0, {n_comps})"
        )
    validate_supplied_mixing(params["A"], (n_comps, n), comp_list, owner=owner)

    # pdftype 1 is the adaptive switcher between families 1 and 4.
    families = {1, 4} if pdftype == 1 else {pdftype}
    codes = {int(code) for code in np.unique(params["pdtype"])}
    if not codes <= families:
        raise ValueError(
            f"{owner}: init_state's sources use density families {sorted(codes)}, "
            f"but this fit has pdftype={pdftype}; mu, beta and rho do not carry "
            "over between families"
        )

    old_sphere = _as_numpy(saved["sphere"])
    # A NaN would make the comparison below false and skip its warning.
    if not np.isfinite(old_sphere).all():
        raise ValueError(f"{owner}: init_state's sphere has non-finite values")
    if old_sphere.shape != sphere.shape or np.linalg.norm(
        old_sphere - sphere
    ) > _SPHERE_RTOL * np.linalg.norm(sphere):
        logger.warning(
            "%s: init_state was fitted in a different sphered space (other data "
            "or other sphering settings). Its mixing matrix is used as is in "
            "this fit's space, so the starting scalp maps differ from the "
            "saved ones.",
            owner,
        )
    return params


# ---------------------------------------------------------------------------
# Periodic checkpoints (issue #312)
# ---------------------------------------------------------------------------

_CHECKPOINT_STEM = "checkpoint_iter_"


def prepare_checkpoint_dir(
    checkpoint_dir: str | Path | None, writestep: int, *, owner: str
) -> Path | None:
    """The directory a fit writes its checkpoints to, created, or ``None``.

    Checkpoints need both settings, so one without the other logs a WARNING and
    writes nothing. A directory that already holds checkpoints is refused: the
    file names count iterations of one fit, so a second fit would overwrite some
    of them and leave the rest looking like its own.

    Raises
    ------
    ValueError
        If ``writestep`` is not an integer of at least 0.
    FileExistsError
        If the directory already holds checkpoints.
    """
    schedule.validate_iteration_setting("writestep", writestep, 0)
    if checkpoint_dir is None or writestep == 0:
        if checkpoint_dir is not None or writestep > 0:
            logger.warning(
                "%s: no checkpoints will be written; they need both "
                "checkpoint_dir and writestep >= 1 (got checkpoint_dir=%r, "
                "writestep=%d).",
                owner,
                None if checkpoint_dir is None else str(checkpoint_dir),
                writestep,
            )
        return None
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pattern = f"{_CHECKPOINT_STEM}*"
    existing = [*directory.glob(pattern), *directory.glob(f"restart_*/{pattern}")]
    if existing:
        raise FileExistsError(
            f"{owner}: checkpoint_dir {str(directory)!r} already holds "
            f"{len(existing)} checkpoint(s) from an earlier fit; pass a new "
            "directory, or delete them first"
        )
    return directory


def restart_checkpoint_dir(directory: Path | None, index: int) -> Path | None:
    """Where restart ``index`` (0-based, as ``restart_seeds_`` is) of a best-of-N
    fit writes its checkpoints: its own subdirectory."""
    return None if directory is None else directory / f"restart_{index:02d}"


def _plain(value: Any) -> Any:
    """``value`` with every NumPy scalar in its dicts, lists and tuples as the
    Python number, which ``torch.load(weights_only=True)`` and JSON require."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    return value


def checkpoint_state(state: dict) -> dict:
    """A mid-fit ``state_dict()`` with the outcome fields ``fit`` sets only at its
    end, so the checkpoint of iteration ``t`` reads as the fit run with
    ``max_iter=t`` and ``keep_best=False``."""
    extra = state["extra"]
    ll = extra["ll_history"][-1]
    outcome = {
        "final_ll": ll,
        "restart_seeds_": [extra["winner_seed"]],
        "restart_lls_": [ll],
        "restart_stop_reasons_": [extra["stop_reason"]],
    }
    return {
        **state,
        "config": _plain(state["config"]),
        "extra": _plain({**extra, **outcome}),
    }


def write_checkpoint(
    directory: Path, index: int, suffix: str, write: Callable[[IO[bytes]], None]
) -> Path | None:
    """Write one checkpoint atomically and return its path.

    The file is ``checkpoint_iter_NNNNNN`` plus ``suffix``, numbered by the
    1-based iteration of the 0-based loop ``index``. ``write`` fills a temporary
    file in the same directory, which is then renamed, so an interrupted write
    never leaves a partial checkpoint under that name.

    A checkpoint that cannot be written (a full disk, say, or a state that
    ``state_dict()`` refuses) must not end a long fit: it is logged at ERROR, the
    earlier checkpoints stay, and the return value is ``None``.
    """
    iteration = schedule.reference_iteration(index)
    target = directory / f"{_CHECKPOINT_STEM}{iteration:06d}{suffix}"
    partial = directory / f".{target.name}.partial"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with partial.open("wb") as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        partial.replace(target)
    except (OSError, RuntimeError) as exc:
        logger.error(
            "Could not write checkpoint %s (%s: %s); the fit continues without it.",
            target,
            type(exc).__name__,
            exc,
        )
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        return None
    return target
