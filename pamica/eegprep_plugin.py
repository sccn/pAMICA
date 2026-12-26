"""EEGPrep plugin function: AMICA on an EEGLAB-style ``EEG`` dataset (issue #385).

EEGPrep finds this module through ``eeglab_plugin.json``, which the
``eeglab.plugins`` entry point names, and imports it when :func:`pop_runamica`
is first used. Nothing here needs EEGPrep, and ``import pamica`` does not import
this module. The MNE-Python wrapper (:mod:`pamica.mne_compat`) and the on-disk
EEGLAB export (:meth:`pamica.AMICA.write_amica_output`) are separate paths.
"""

import inspect
from copy import deepcopy
from typing import Any, Optional

import numpy as np
import torch

from .amica import AMICA
from .errors import DegenerateFitError
from .restarts import ERROR_STOP_REASON
from .version import __version__


def pop_runamica(
    EEG: dict,
    *,
    n_models: int = 1,
    n_mixtures: int = 3,
    max_iter: int = 2000,
    pcakeep: Optional[int] = None,
    backend: str = "torch",
    do_newton: bool = False,
    do_reject: bool = False,
    seed: Optional[int] = None,
    device: Any = None,
    verbose: bool = True,
    return_com: bool = False,
    **kwargs,
) -> Any:
    """Decompose an EEGLAB-style dataset by AMICA and fill its ICA fields.

    Parameters
    ----------
    EEG : dict
        EEGLAB/EEGPrep dataset. ``EEG["data"]`` is ``(n_channels, n_samples)``
        or, for epoched data, ``(n_channels, n_times, n_trials)``; the epochs
        are joined in time order for the fit. The dataset is not modified.
    n_models : int, default=1
        Number of ICA models. The ICA fields hold the most probable one.
    n_mixtures : int, default=3
        Number of mixture components per source (``n_mix`` of
        :class:`pamica.AMICA`).
    max_iter : int, default=2000
        Maximum number of iterations.
    pcakeep : int, optional
        Number of principal components to keep.
    backend : {"torch", "mlx"}, default="torch"
        See :class:`pamica.AMICA`.
    do_newton : bool, default=False
        Whether to use Newton updates.
    do_reject : bool, default=False
        Whether to reject unlikely samples during the fit.
    seed : int, optional
        Seed of the initialization.
    device : str or torch.device, optional
        PyTorch device; must stay ``None`` with ``backend="mlx"``.
    verbose : bool, default=True
        Whether to show progress during the fit.
    return_com : bool, default=False
        Whether to also return the history command, as EEGPrep's menus and
        console ask every ``pop_*`` function to do.
    **kwargs
        Further arguments of :meth:`pamica.AMICA.fit`, such as ``lrate`` or
        ``block_size``.

    Returns
    -------
    EEG : dict
        A copy of the dataset with these fields replaced. Components are in
        EEGLAB's order, highest back-projected variance first.

        - ``icasphere``: sphering matrix, ``(n_components, n_channels)``.
        - ``icaweights``: unmixing matrix of the sphered data,
          ``(n_components, n_components)``.
        - ``icawinv``: scalp maps, ``pinv(icaweights @ icasphere)``.
        - ``icachansind``: 0-based channel indices, EEGPrep's convention.
        - ``icaact``: empty. ``eeg_checkset``, which EEGPrep runs when it
          stores a dataset, computes the activations and scales the components
          to root-mean-square microvolts; it skips the scaling when
          activations are already there.
        - ``etc["amica"]``: the fit record and the parameters of every model;
          see :func:`_amica_record`, :func:`_run_record` and
          :func:`_settings`.

        ``etc["ic_classification"]`` is dropped, since its labels describe the
        components that were replaced.
    command : str
        Only with ``return_com=True``: the Python call that repeats this run.

    Raises
    ------
    ValueError
        If ``EEG["data"]`` is not a 2D or 3D array.
    DegenerateFitError
        If the fit ended degenerate (issue #50). A subclass of
        ``RuntimeError``, exported by :mod:`pamica`, whose ``stop_reason``
        says why. A fit that cannot go on because its mixing matrix became
        singular has ``"restart_error"``.
    RejectionExhaustedError
        If outlier rejection left no samples. A subclass of ``ValueError`` from
        :mod:`pamica.restarts`.
    """
    data = np.asarray(EEG["data"])
    if data.ndim not in (2, 3):
        raise ValueError(
            "EEG['data'] must be (n_channels, n_samples) or "
            f"(n_channels, n_times, n_trials), got shape {data.shape}"
        )
    # Fortran order keeps each trial's samples consecutive.
    X = np.ascontiguousarray(
        data.astype(np.float64).reshape(data.shape[0], -1, order="F")
    )

    model = AMICA(
        n_models=n_models,
        n_mix=n_mixtures,
        device=device,
        verbose=verbose,
        backend=backend,
    )
    try:
        model.fit(
            X,
            max_iter=max_iter,
            do_newton=do_newton,
            do_reject=do_reject,
            pcakeep=pcakeep,
            seed=seed,
            **kwargs,
        )
    except torch.linalg.LinAlgError as exc:
        # The PyTorch backend marks the fit when a singular mixing matrix ends
        # it; without that mark the error is about something else.
        if model._failed_stop_reason != ERROR_STOP_REASON:
            raise
        raise DegenerateFitError(
            f"The fit ended degenerate (stop_reason={ERROR_STOP_REASON!r}): {exc} "
            f"Lower lrate, disable Newton, or check data conditioning, then refit.",
            stop_reason=ERROR_STOP_REASON,
        ) from exc

    sphere = model.get_sphere()  # refuses a degenerate fit
    record = _amica_record(model)
    settings = _settings(model, max_iter=max_iter, fit_options=kwargs)
    record.update(_run_record(model, n_samples=X.shape[1], settings=settings))
    record["settings"] = settings
    weights = record["W"][:, :, 0].copy()

    output = deepcopy(EEG)
    output["icasphere"] = sphere
    output["icaweights"] = weights
    output["icawinv"] = np.linalg.pinv(weights @ sphere)
    output["icachansind"] = np.arange(data.shape[0])
    output["icaact"] = np.array([])
    # An EEG without metadata can hold an empty array here instead of a dict.
    if not isinstance(output.get("etc"), dict):
        output["etc"] = {}
    output["etc"].pop("ic_classification", None)
    output["etc"]["amica"] = record

    if not return_com:
        return output
    options = {
        "n_models": n_models,
        "n_mixtures": n_mixtures,
        "max_iter": max_iter,
        "pcakeep": pcakeep,
        "backend": backend,
        "do_newton": do_newton,
        "do_reject": do_reject,
        "seed": seed,
        "device": None if device is None else str(device),
        "verbose": verbose,
        **kwargs,
    }
    arguments = ", ".join(f"{name}={value!r}" for name, value in options.items())
    return output, f"EEG = pop_runamica(EEG, {arguments})"


def _amica_record(model: AMICA) -> dict:
    """The fit record and every model's parameters, for ``EEG["etc"]["amica"]``.

    Models are ordered by probability and each model's components by
    back-projected variance, the order EEGLAB's ``loadmodout15.m`` applies.
    Unlike there, the scales stay as fitted. The parameters follow its axes:
    ``W`` is ``(n_components, n_components, n_models)``, ``c`` is
    ``(n_components, n_models)``, and ``alpha``, ``mu``, ``sbeta`` and ``rho``
    are ``(n_mixtures, n_components, n_models)``. Together with ``data_mean``
    and ``EEG["icasphere"]``, model ``h``'s sources, which the densities
    describe, are ``W[:, :, h] @ (icasphere @ (x - data_mean) - c[:, h])``.
    """
    fitted: Any = model.model_
    gm = _to_numpy(fitted.gm)
    models = np.argsort(-gm)
    orders = [model.variance_order(model_idx=int(h)) for h in models]
    comp_list = _to_numpy(fitted.comp_list).astype(int)

    def density(parameter) -> np.ndarray:
        values = _to_numpy(parameter)
        return np.stack(
            [values[:, comp_list[order, h]] for h, order in zip(models, orders)],
            axis=-1,
        )

    assert model.final_ll_ is not None
    return {
        "backend": model.backend,
        "n_models": model.n_models,
        "n_mixtures": model.n_mix,
        "final_ll": float(model.final_ll_),
        "converged": bool(model.converged_),
        "stop_reason": model.stop_reason_,
        "gm": gm[models],
        "alpha": density(fitted.alpha),
        "mu": density(fitted.mu),
        "sbeta": density(fitted.beta),
        "rho": density(fitted.rho),
        "W": np.stack(
            [
                model.get_unmixing_matrix(int(h))[order].astype(np.float64)
                for h, order in zip(models, orders)
            ],
            axis=-1,
        ),
        "c": np.stack([model.get_model_center(int(h)) for h in models], axis=-1),
        "data_mean": model.get_mean(),
    }


def _run_record(model: AMICA, n_samples: int, settings: dict) -> dict:
    """How the fit ran, for ``EEG["etc"]["amica"]``.

    Both backends give the same keys, and every value can be saved in a
    ``.set`` file. An absent value is an empty array, as an empty EEGLAB field
    is.

    - ``version``: pamica's version.
    - ``torch``: PyTorch's version; absent with ``backend="mlx"``, which does
      not compute with it.
    - ``seed``: the seed that the returned parameters started from. With
      ``n_restarts > 1`` it is the winning restart's. Absent if none was given,
      or if the start did not come from it (``init_state`` or ``fix_init``);
      ``settings["seed"]`` keeps what was passed.
    - ``dtype``: precision of the fit, such as ``"float64"``; always
      ``"float32"`` with ``backend="mlx"``.
    - ``device``: where the parameters are, such as ``"cpu"`` or ``"cuda:0"``;
      MLX's default device, ``"gpu"`` or ``"cpu"``, with ``backend="mlx"``.
    - ``n_iter``: number of iterations run.
    - ``ll_history``: log-likelihood of each of them, float64. It is the whole
      trajectory, also when ``keep_best`` returned an earlier iterate, whose
      log-likelihood is then ``final_ll``.
    - ``rank``: number of components per model that were fitted, whatever
      ``pcakeep`` or ``pcadb`` asked for.
    - ``rejection_passes``, ``n_good_samples``, ``n_rejected_samples``: outcome
      of ``do_reject``; 0, every sample and 0 without it.
    """
    fitted: Any = model.model_
    if model.backend == "torch":
        torch_version: Any = str(torch.__version__)
        device = str(fitted.A.device)
    else:
        import mlx.core as mx  # ty: ignore[unresolved-import]

        torch_version = None
        device = mx.default_device().type.name
    ll_history = np.array(fitted.ll_history, dtype=np.float64)
    seeded = not (settings["init_state"] or settings["fix_init"])
    n_good = n_samples if fitted.good_idx is None else len(fitted.good_idx)
    return {
        "version": __version__,
        "torch": _savable(torch_version),
        "seed": _savable(fitted.seed if seeded else None),
        "dtype": str(fitted.A.dtype).rsplit(".", 1)[-1],
        "device": device,
        "n_iter": len(ll_history),
        "ll_history": ll_history,
        "rank": int(fitted.n_channels),
        "rejection_passes": int(fitted.numrej),
        "n_good_samples": n_good,
        "n_rejected_samples": n_samples - n_good,
    }


def _settings(model: AMICA, max_iter: int, fit_options: dict) -> dict:
    """Every setting of the fit, defaults included, under the names that
    :func:`pop_runamica` takes.

    The backend's own are the arguments of its constructor, read from the fitted
    model: ``block_size`` is the tuned one under ``do_opt_block``, while the
    rates that the fit anneals keep their starting values. The model does not
    hold the arguments of its ``fit`` method, so ``max_iter`` and ``mir_step``
    are the values passed to it. ``init_state`` is a flag here: true if the fit
    started from given parameters, which are not recorded. Checkpointing is left
    out, because it does not change the fit. ``dtype`` and ``device`` are in
    :func:`_run_record`.

    A setting that another one overrides keeps the value it was given:
    ``keep_best`` is inactive under ``do_reject`` and ``share_comps``,
    ``pcakeep`` and ``pcadb`` without ``do_sphere``, ``pcadb`` when ``pcakeep``
    is set, and ``seed`` with ``init_state`` or ``fix_init``.
    """
    fitted: Any = model.model_
    arguments = inspect.signature(type(fitted)).parameters
    settings = {
        "n_models": fitted.n_models,
        "n_mixtures": fitted.n_mix,
        "max_iter": max_iter,
        **{
            name: getattr(fitted, _AS_PASSED.get(name, name))
            for name in arguments
            if name not in ("n_channels", "n_mix", "device", "dtype")
        },
        "mir_step": fit_options.get("mir_step", 0),
        "init_state": fit_options.get("init_state") is not None,
    }
    return {name: _savable(value) for name, value in settings.items()}


# Settings that a fit changes, and where the backends keep the value passed.
_AS_PASSED = {
    "lrate": "lrate0",
    "newtrate": "newtrate0",
    "rholrate": "rholrate0",
    "seed": "_init_seed",
}


def _savable(value: Any) -> Any:
    """``value`` as a ``.set`` file can hold it: an empty array for ``None``,
    which ``scipy.io.savemat`` refuses, an array for a sequence, and the type's
    name for any other object, such as a ``numpy.random`` bit generator as
    ``seed``, whose own text holds a memory address."""
    if value is None:
        return np.array([])
    if isinstance(value, (bool, int, float, str, np.generic, np.ndarray)):
        return value
    array = np.array(value)
    return type(value).__name__ if array.dtype == object else array


def _to_numpy(parameter) -> np.ndarray:
    """A PyTorch or MLX parameter as a float64 NumPy array."""
    if hasattr(parameter, "detach"):
        parameter = parameter.detach().cpu()
    return np.array(parameter).astype(np.float64)
