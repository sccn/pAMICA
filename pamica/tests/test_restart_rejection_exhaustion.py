"""Rejection exhaustion is one failed restart, not a failed search (issue #319).

``_reject_outliers`` raises when a pass would drop every remaining sample. Which
samples a pass drops depends on the trajectory, so under ``n_restarts > 1``
another seed can survive the same settings, and every backend has to record the
exhausted restart and move on. The decision is shared
(``pamica.restarts.RejectionExhaustedError``), so it is tested here once per
backend.

A real fit cannot reach the branch: the largest of any finite log-likelihood
vector is always kept, and a non-finite one stops the loop earlier. These tests
therefore use the error-injection subclass of ``.rules/testing.md``. For the
listed seeds it changes only the INPUT of one rejection pass (the threshold, or
one per-sample log-likelihood) and then calls the real method, so the exception
is the one production code raises. Every other line runs unmodified on the
bundled EEG.
"""

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pamica import AMICA, AMICA_NumPy, AMICATorchNG, restarts
from pamica.numpy_impl.data import load_data_file

_FDT = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.fdt"
NW = 32
FIELD = 30504
MAX_ITER = 5
SEEDS = [54, 50, 42]
REASON = restarts.REJECTION_EXHAUSTED_STOP_REASON
# One pass, on the third of five iterations: a restart that is not exhausted
# goes through a genuine rejection and keeps iterating afterwards.
REJECT: dict[str, Any] = dict(
    do_reject=True, rejsig=3.0, rejstart=3, rejint=1, maxrej=1
)

_CLASSES: dict[str, Any] = {"torch": AMICATorchNG, "numpy": AMICA_NumPy}
try:  # MLX is optional and Apple-Silicon only.
    import mlx.core as mx  # ty: ignore[unresolved-import]

    from pamica.mlx_impl import AMICAMLXNG

    if mx.default_device().type == mx.DeviceType.gpu:
        _CLASSES["mlx"] = AMICAMLXNG
except ImportError:  # pragma: no cover - exercised on non-Apple hosts
    pass

pytestmark = pytest.mark.skipif(not _FDT.exists(), reason="sample data missing")
each_backend = pytest.mark.parametrize("backend", list(_CLASSES))


@pytest.fixture(scope="module")
def real_data() -> np.ndarray:
    data = load_data_file(str(_FDT), NW, FIELD, dtype=np.float32)
    return data[:, :4096].astype(np.float64)


def _exhaust(model: Any, real_pass: Any, args: tuple, cause: str) -> None:
    """Run the real rejection pass on an input that leaves no samples."""
    if cause == "threshold":
        # Far above every log-likelihood; the constructor rejects such a rejsig.
        rejsig, model.rejsig = model.rejsig, -1e6
        try:
            real_pass(*args)
        finally:
            model.rejsig = rejsig
    elif args:  # torch and MLX pass the statistic in
        args[0][7] = float("nan")
        real_pass(*args)
    else:  # NumPy reads it from the instance
        model._last_ll_samples = model._last_ll_samples.copy()
        model._last_ll_samples[7] = np.nan
        real_pass()


def _exhausting(base: Any) -> Any:
    """``base`` with rejection exhausted for ``exhaust_seeds`` only."""

    class _ExhaustForSeeds(base):
        exhaust_seeds: tuple = ()
        cause = "threshold"

        def _reject_outliers(self, *args: Any) -> None:
            if self.seed in self.exhaust_seeds:
                _exhaust(self, super()._reject_outliers, args, self.cause)
            else:
                super()._reject_outliers(*args)

    return _ExhaustForSeeds


def _new(backend: str, base: Any = None, **kwargs: Any) -> Any:
    cls = _CLASSES[backend] if base is None else base
    sizes: dict[str, Any]
    if backend == "numpy":
        sizes = dict(num_mix=3, max_iter=MAX_ITER, use_tqdm=False)
    else:
        sizes = {"n_channels": NW, "n_mix": 3}
        if backend == "torch":
            sizes["device"] = "cpu"
    return cls(**sizes, **REJECT, **kwargs)


def _search(backend: str, exhaust_seeds: Any, cause: str = "threshold") -> Any:
    model = _new(
        backend,
        _exhausting(_CLASSES[backend]),
        seed=0,
        n_restarts=len(SEEDS),
        restart_seeds=SEEDS,
    )
    model.exhaust_seeds = tuple(exhaust_seeds)
    model.cause = cause
    return model


def _fit(backend: str, model: Any, data: np.ndarray) -> Any:
    if backend == "numpy":
        return model.fit(data)
    return model.fit(data, max_iter=MAX_ITER, verbose=False)


def _final_ll(backend: str, model: Any) -> float:
    return float(model.ll[-1] if backend == "numpy" else model.final_ll_)


def _capture(backend: str, model: Any, caplog: Any) -> Any:
    """Warnings of the backend's own logger (NumPy's does not propagate)."""
    if backend == "numpy":
        model.logger.addHandler(caplog.handler)
    return caplog.at_level(logging.WARNING)


@pytest.fixture(scope="module")
def independent_fits(real_data) -> dict[str, list]:
    """The production class, fitted once per seed: the search's oracle."""
    return {
        backend: [_fit(backend, _new(backend, seed=s), real_data) for s in SEEDS]
        for backend in _CLASSES
    }


@each_backend
@pytest.mark.parametrize("cause", ["threshold", "nonfinite"])
def test_an_exhausted_restart_does_not_abort_the_search(
    backend, cause, real_data, independent_fits, caplog
):
    """The seed that would have won is exhausted: it is recorded, the other
    seeds still run, and the best of them is the fitted model, state for state."""
    fits = independent_fits[backend]
    lls = [_final_ll(backend, fit) for fit in fits]
    lost = int(np.argmax(lls))
    survivors = [i for i in range(len(SEEDS)) if i != lost]
    expected = max(survivors, key=lambda i: lls[i])
    assert all(fit.good_idx.shape[0] < real_data.shape[1] for fit in fits), (
        "the surviving restarts must go through a genuine rejection"
    )

    model = _search(backend, [SEEDS[lost]], cause)
    with _capture(backend, model, caplog):
        _fit(backend, model, real_data)

    assert model.restart_seeds_ == SEEDS
    assert model.restart_stop_reasons_[lost] == REASON
    assert math.isnan(model.restart_lls_[lost])
    for i in survivors:
        assert model.restart_lls_[i] == lls[i]
        assert model.restart_stop_reasons_[i] == fits[i].stop_reason
    assert model.seed == SEEDS[expected]
    for name in ("A", "W", "mu", "good_idx"):
        np.testing.assert_array_equal(
            np.array(getattr(model, name)), np.array(getattr(fits[expected], name))
        )
    assert model.transform(real_data).shape[0] == NW

    cause_text = "removed all" if cause == "threshold" else "non-finite"
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        f"seed={SEEDS[lost]}" in m and repr(REASON) in m and cause_text in m
        for m in messages
    ), messages


@each_backend
def test_every_restart_exhausted_leaves_a_degenerate_model(
    backend, real_data, tmp_path, caplog
):
    """Nothing to select: ``fit`` returns, and issue #50's contract refuses the
    model, with the per-restart records still readable."""
    model = _search(backend, SEEDS)
    if backend == "numpy":
        model.outdir = str(tmp_path)
    with _capture(backend, model, caplog):
        _fit(backend, model, real_data)

    assert model.stop_reason == REASON
    assert model.restart_seeds_ == SEEDS
    assert model.restart_stop_reasons_ == [REASON] * len(SEEDS)
    assert all(math.isnan(ll) for ll in model.restart_lls_)
    assert any(
        "All 3 restarts ended degenerate" in r.getMessage() for r in caplog.records
    )
    with pytest.raises(RuntimeError):
        model.transform(real_data)
    if backend == "numpy":
        assert model.converged is False
        assert not (tmp_path / "W").exists(), "a degenerate fit must not be written"
    else:
        assert math.isnan(model.final_ll_)
        with pytest.raises(RuntimeError, match="degenerate"):
            model.state_dict()


@each_backend
def test_a_single_fit_still_raises_and_is_marked_degenerate(backend, real_data):
    """``n_restarts=1`` keeps raising a ``ValueError``. The raise comes after the
    iteration's update, so the instance must not report a healthy outcome, not
    even the one an earlier successful fit left on it."""
    model = _new(backend, _exhausting(_CLASSES[backend]), seed=SEEDS[0])
    _fit(backend, model, real_data)
    assert model.stop_reason != REASON
    assert math.isfinite(_final_ll(backend, model))

    model.exhaust_seeds = (SEEDS[0],)
    with pytest.raises(ValueError, match="removed all") as raised:
        _fit(backend, model, real_data)

    assert isinstance(raised.value, restarts.RejectionExhaustedError)
    assert model.stop_reason == REASON
    if backend != "numpy":
        assert math.isnan(model.final_ll_)
    with pytest.raises(RuntimeError):
        model.transform(real_data)


@each_backend
@pytest.mark.parametrize("cause", ["threshold", "nonfinite"])
def test_a_direct_rejection_call_marks_the_instance(backend, cause, real_data):
    """``_reject_outliers`` marks a healthy fitted model itself, without relying
    on the fit loop around it."""
    model = _fit(backend, _new(backend, seed=SEEDS[0]), real_data)
    model.transform(real_data)  # usable before the call

    args: tuple = ()
    if backend == "torch":
        args = (torch.from_numpy(model._llt_lt.copy()),)
    elif backend == "mlx":
        args = (model._llt_lt.copy(),)
    with pytest.raises(restarts.RejectionExhaustedError):
        _exhaust(model, model._reject_outliers, args, cause)

    assert model.stop_reason == REASON
    if backend == "numpy":
        assert model.converged is False
    else:
        assert math.isnan(model.final_ll_)
    with pytest.raises(RuntimeError):
        model.transform(real_data)


@each_backend
def test_an_unrelated_value_error_still_ends_the_search(backend, real_data):
    """Only the dedicated type is caught. A plain ``ValueError`` from the same
    call site propagates from the first restart, and so does a bad argument."""
    started = []

    class _PlainValueError(_CLASSES[backend]):
        def _reject_outliers(self, *args: Any) -> None:
            started.append(self.seed)
            raise ValueError("operands could not be broadcast together")

    kwargs: dict[str, Any] = dict(seed=0, n_restarts=len(SEEDS), restart_seeds=SEEDS)
    with pytest.raises(ValueError, match="broadcast") as raised:
        _fit(backend, _new(backend, _PlainValueError, **kwargs), real_data)
    assert not isinstance(raised.value, restarts.RejectionExhaustedError)
    assert started == SEEDS[:1]

    with pytest.raises(ValueError):
        _fit(backend, _new(backend, **kwargs), real_data[0])


@each_backend
def test_the_reason_is_degenerate_on_every_backend(backend):
    assert REASON in _CLASSES[backend]._DEGENERATE_STOP_REASONS


def test_failures_are_recorded_under_the_reason_that_caused_them():
    exhausted = restarts.RejectionExhaustedError("no samples left")
    assert restarts.failure_stop_reason(exhausted) == "rejection_exhausted"
    singular = np.linalg.LinAlgError("Singular matrix")
    assert restarts.failure_stop_reason(singular) == restarts.ERROR_STOP_REASON
    assert "'rejection_exhausted'" in restarts.error_message(0, 2, 7, exhausted)
    assert "'restart_error'" in restarts.error_message(0, 2, 7, singular)


@pytest.mark.parametrize("backend", [b for b in _CLASSES if b != "numpy"])
def test_the_wrapper_survives_one_exhausted_seed_and_refuses_all(
    backend, real_data, monkeypatch
):
    """End to end through ``AMICA``, which builds the backend itself."""
    real_pass = _CLASSES[backend]._reject_outliers
    exhausted: set = set()

    def reject(self: Any, ll_vec: Any) -> None:
        if self.seed in exhausted:
            _exhaust(self, lambda ll: real_pass(self, ll), (ll_vec,), "threshold")
        else:
            real_pass(self, ll_vec)

    monkeypatch.setattr(_CLASSES[backend], "_reject_outliers", reject)
    device = {"device": "cpu"} if backend == "torch" else {}
    wrapper = AMICA(n_models=1, n_mix=3, backend=backend, verbose=False, **device)
    fit_kwargs: dict[str, Any] = dict(
        max_iter=MAX_ITER, n_restarts=2, restart_seeds=SEEDS[:2], **REJECT
    )

    exhausted.add(SEEDS[0])
    wrapper.fit(real_data, **fit_kwargs)
    assert wrapper.converged_ is True
    assert wrapper.restart_stop_reasons_[0] == REASON
    assert np.isfinite(wrapper.transform(real_data)).all()

    exhausted.add(SEEDS[1])
    wrapper.fit(real_data, **fit_kwargs)
    assert wrapper.converged_ is False
    assert wrapper.stop_reason_ == REASON
    with pytest.raises(RuntimeError, match="degenerate"):
        wrapper.transform(real_data)
