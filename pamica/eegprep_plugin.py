"""EEGPrep plugin function: AMICA on an EEGLAB-style ``EEG`` dataset (issue #385).

EEGPrep finds this module through ``eeglab_plugin.json``, which the
``eeglab.plugins`` entry point names, and imports it when :func:`pop_runamica`
is first used. Nothing here needs EEGPrep, and ``import pamica`` does not import
this module. The MNE-Python wrapper (:mod:`pamica.mne_compat`) and the on-disk
EEGLAB export (:meth:`pamica.AMICA.write_amica_output`) are separate paths.
"""

from copy import deepcopy
from typing import Any, Optional

import numpy as np

from .amica import AMICA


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
          see :func:`_amica_record`.

        ``etc["ic_classification"]`` is dropped, since its labels describe the
        components that were replaced.
    command : str
        Only with ``return_com=True``: the Python call that repeats this run.

    Raises
    ------
    ValueError
        If ``EEG["data"]`` is not a 2D or 3D array.
    RuntimeError
        If the fit ended degenerate (issue #50).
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
    model.fit(
        X,
        max_iter=max_iter,
        do_newton=do_newton,
        do_reject=do_reject,
        pcakeep=pcakeep,
        seed=seed,
        **kwargs,
    )

    sphere = model.get_sphere()  # refuses a degenerate fit
    record = _amica_record(model)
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


def _to_numpy(parameter) -> np.ndarray:
    """A PyTorch or MLX parameter as a float64 NumPy array."""
    if hasattr(parameter, "detach"):
        parameter = parameter.detach().cpu()
    return np.array(parameter).astype(np.float64)
