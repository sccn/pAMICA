"""A float32 fit does not lower its learning rate on rounding error (issue #362).

Late in a long fit, the log-likelihood gains per iteration fall below what a
float32 log-likelihood resolves, so it steps down about as often as up. Counting
each of those steps as a decrease halved ``lrate`` until the ``lrate`` floor, or
the ``min_dll`` stop, ended the fit short of the float64 solution. The two
comparisons now go through :func:`pamica.schedule.is_ll_decrease` and
:func:`pamica.schedule.is_small_gain`, which every backend calls: strict in
float64, with a tolerance in float32 (ADR 0009).

Every claim is observed on real fits of the bundled sample EEG, with no mocks
(``.rules/testing.md``). The code before the change is loaded from git beside the
live package (:mod:`pamica.tests.pre_change`), so "unchanged in float64" and
"stopped early before" are both measured here, on the machine running the test.
Cross-backend by design (``.rules/backend_parity.md``): PyTorch and NumPy always
run; MLX skips per test, never the module.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from pamica import AMICA, schedule
from pamica.tests.pre_change import load_pre_change_package
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
FIELD = 30504
N_FRAMES = 8192
# dev just before issue #362.
PRE_CHANGE_COMMIT = "198a3997c71e4a135275e55460a1375a734aa855"
FLOAT32_BACKENDS = ["torch32", "mlx"]
FLOAT64_BACKENDS = ["torch64", "numpy"]

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")

# Four channels of the recording reach the plateau, where the gains drop below
# float32 resolution, within a few hundred cheap iterations. Measured there (seeds
# 42, 1, 2 and 7): float64 never decreases, and strict float32 counts 29 rounding
# steps, none above 4 eps * |LL|, and stops on the lrate floor at iteration 457 to
# 530. minlrate and maxdecs only make the floor cheap to reach.
_PLATEAU: Dict[str, Any] = dict(
    lrate=0.05,
    do_newton=True,
    newt_start=20,
    newtrate=1.0,
    maxdecs=2,
    minlrate=1e-4,
    block_size=512,
    use_grad_norm=False,
)
_PLATEAU_ITERS = 700
# A step that overshoots early, so the likelihood really decreases.
_OVERSHOOT: Dict[str, Any] = dict(lrate=0.6, maxdecs=2, block_size=1024)
_OVERSHOOT_ITERS = 30


@pytest.fixture(scope="module")
def X() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=32, field_dim=FIELD)
    return data.astype(np.float64)[:, :N_FRAMES]


@pytest.fixture(scope="module")
def pre362(tmp_path_factory) -> Any:
    """The pamica package before this change, imported beside the live one."""
    return load_pre_change_package(
        PRE_CHANGE_COMMIT, "pamica_pre362", tmp_path_factory.mktemp("pre362")
    )


def _backend_class(backend: str, package: str = "pamica") -> Any:
    """``backend``'s class from ``package``; skips this test without MLX."""
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core", reason="MLX not installed")
        if mx.default_device().type != mx.DeviceType.gpu:
            pytest.skip("no Apple GPU")
        return importlib.import_module(f"{package}.mlx_impl.core").AMICAMLXNG
    if backend == "numpy":
        return importlib.import_module(f"{package}.numpy_impl.core").AMICA
    return importlib.import_module(f"{package}.torch_impl.core").AMICATorchNG


def _model(
    backend: str, n_channels: int, max_iter: int, package: str = "pamica", **cfg: Any
) -> Any:
    """An unfitted backend; ``cfg`` uses the PyTorch and MLX names."""
    cls = _backend_class(backend, package)
    if backend == "numpy":
        return cls(
            num_models=cfg.pop("n_models", 1),
            num_mix=3,
            max_iter=max_iter,
            use_tqdm=False,
            writestep=10**7,
            **cfg,
        )
    if backend != "mlx":
        cfg["device"] = "cpu"
        cfg["dtype"] = torch.float32 if backend == "torch32" else torch.float64
    return cls(n_channels=n_channels, n_mix=3, **cfg)


@pytest.fixture(scope="module")
def plateau(X, pre362) -> Any:
    """``plateau(backend, package="pamica", **cfg)``: a ``_PLATEAU`` fit on four
    channels, run once per module for each configuration and only read after."""
    fits: Dict[Any, Any] = {}

    def get(backend: str, package: str = "pamica", **cfg: Any) -> Any:
        key = (backend, package, tuple(sorted(cfg.items())))
        if key not in fits:
            cfg = {**_PLATEAU, **cfg}
            fits[key] = _fit(backend, X[:4], _PLATEAU_ITERS, package=package, **cfg)
        return fits[key]

    return get


def _fit(backend: str, x: np.ndarray, max_iter: int, **cfg: Any) -> Any:
    cfg.setdefault("seed", 42)
    model = _model(backend, x.shape[0], max_iter, **cfg)
    if backend == "numpy":
        model.fit(x)
    else:
        model.fit(x, max_iter=max_iter, verbose=False)
    return model


def _ll(model: Any) -> np.ndarray:
    return np.array(model.ll if hasattr(model, "ll") else model.ll_history)


def _state(model: Any) -> Dict[str, np.ndarray]:
    """Everything a fit leaves behind that the learning rate reaches."""
    names = ["A", "W", "mu", "beta", "rho", "alpha", "gm", "c"]
    names += ["lrate", "newtrate", "rholrate", "rholrate_cap"]
    # The lrate ceiling is lrate_cap, except in NumPy, which lowers lrate0.
    names.append("lrate_cap" if hasattr(model, "lrate_cap") else "lrate0")
    return {"ll": _ll(model), **{n: np.array(getattr(model, n)) for n in names}}


def _assert_identical(live: Any, before: Any) -> None:
    got, want = _state(live), _state(before)
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    assert live.stop_reason == before.stop_reason


def _tolerance(ll: np.ndarray) -> np.ndarray:
    """The documented default, written out: 8 float32 epsilons of ``|LL|``."""
    return 8 * float(np.finfo(np.float32).eps) * np.maximum(1.0, np.abs(ll[:-1]))


# --- float64 is untouched ---------------------------------------------------


@pytest.mark.parametrize("backend", FLOAT64_BACKENDS)
@pytest.mark.parametrize(
    "cfg",
    [
        dict(_OVERSHOOT, do_newton=True, newt_start=15, newtrate=2.0, seed=3),
        dict(_OVERSHOOT, n_models=2, seed=3),
    ],
    ids=["newton", "two-models"],
)
def test_float64_fit_with_decreases_is_bit_identical(X, pre362, backend, cfg):
    """The likelihood trajectory, every parameter and every rate, on fits that
    take the decrease branch and its ratchets."""
    live = _fit(backend, X, 40, **cfg)
    before = _fit(backend, X, 40, package="pamica_pre362", **cfg)
    assert (np.diff(_ll(live)) < 0).sum() >= cfg["maxdecs"]
    _assert_identical(live, before)


@pytest.mark.parametrize("backend", FLOAT64_BACKENDS)
def test_float64_min_dll_stop_is_bit_identical(plateau, backend):
    live = plateau(backend, min_dll=1e-6)
    before = plateau(backend, "pamica_pre362", min_dll=1e-6)
    assert len(_ll(live)) < _PLATEAU_ITERS
    _assert_identical(live, before)


def test_float64_ignores_the_tolerance(X):
    """A tolerance wide enough to hide every decrease changes nothing."""
    cfg = dict(_OVERSHOOT, seed=3)
    default = _fit("torch64", X, _OVERSHOOT_ITERS, **cfg)
    wide = _fit("torch64", X, _OVERSHOOT_ITERS, float32_ll_tol=1.0, **cfg)
    assert (np.diff(_ll(default)) < 0).any()
    _assert_identical(wide, default)


# --- float32 runs past rounding error ---------------------------------------


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
def test_float32_newton_fit_survives_rounding_error(plateau, backend):
    """Before the change the fit stops on the ``lrate`` floor without one
    decrease that rounding does not explain; now it runs the whole budget at
    the full Newton rate and ends closer to the float64 fit."""
    exact = plateau("torch64", use_min_dll=False)
    before = plateau(backend, "pamica_pre362", use_min_dll=False)
    live = plateau(backend, use_min_dll=False)

    ll_before = _ll(before)
    assert before.stop_reason == "lrate_floor"
    assert len(ll_before) < _PLATEAU_ITERS
    assert (-np.diff(ll_before) <= _tolerance(ll_before)).all()

    assert live.stop_reason == exact.stop_reason == "max_iter"
    assert (np.diff(_ll(live)) < 0).sum() > 10  # the rounding steps are there
    assert live.lrate == exact.lrate == _PLATEAU["newtrate"]
    gap_before = abs(before.final_ll_ - exact.final_ll_)
    gap_live = abs(live.final_ll_ - exact.final_ll_)
    assert gap_live < 2e-6
    assert gap_live < gap_before / 5


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
def test_default_min_dll_does_not_stop_a_float32_fit_early(plateau, backend):
    """The default ``min_dll=1e-9`` is far below one float32 rounding step. The
    float64 fit is still gaining more than that when the budget ends."""
    assert plateau(backend, "pamica_pre362").stop_reason == "min_dll"
    assert plateau("torch64").stop_reason == "max_iter"
    assert plateau(backend).stop_reason == "max_iter"


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
def test_min_dll_still_stops_a_float32_fit(plateau, backend):
    """A ``min_dll`` below the tolerance is measured over more iterations, so
    the stop still works, near the likelihood where float64 stops."""
    exact = plateau("torch64", min_dll=1e-7)
    live = plateau(backend, min_dll=1e-7)
    assert live.stop_reason == exact.stop_reason == "min_dll"
    assert abs(live.final_ll_ - exact.final_ll_) < 2e-5


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
@pytest.mark.parametrize("stops", [dict(use_min_dll=False), {}], ids=["floor", "dll"])
def test_zero_tolerance_restores_the_strict_comparison(plateau, backend, stops):
    """The escape hatch: bit-identical to the code before the change, through
    both stops the rounding error used to reach."""
    _assert_identical(
        plateau(backend, float32_ll_tol=0.0, **stops),
        plateau(backend, "pamica_pre362", **stops),
    )


# --- a real decrease still counts -------------------------------------------


def _lrate_steps(backend: str, x: np.ndarray) -> tuple[np.ndarray, List[int]]:
    """Fit ``_OVERSHOOT`` and return the likelihoods with the iterations on
    which the response halved ``lrate``, seen by a call-recording spy on the
    real ``_update_parameters`` (``.rules/testing.md``)."""
    cfg: Dict[str, Any] = {**_OVERSHOOT, "seed": 3}
    model = _model(backend, x.shape[0], _OVERSHOOT_ITERS, **cfg)
    handed_in: List[float] = []
    left: List[float] = [model.lrate]
    original = model._update_parameters

    def spy(*args):
        handed_in.append(model.lrate)
        original(*args)
        left.append(model.lrate)

    model._update_parameters = spy
    if backend == "numpy":
        model.fit(x)
    else:
        model.fit(x, max_iter=_OVERSHOOT_ITERS, verbose=False)
    halved = [i for i, (a, b) in enumerate(zip(left, handed_in)) if b == a * 0.5]
    return _ll(model), halved


@pytest.mark.parametrize("backend", [*FLOAT32_BACKENDS, *FLOAT64_BACKENDS])
def test_a_real_decrease_halves_lrate(X, backend):
    """Every backend halves ``lrate`` on exactly the iterations whose
    likelihood fell, and the first is the same one as in float64 PyTorch."""
    ll, halved = _lrate_steps(backend, X)
    falls = np.flatnonzero(np.diff(ll) < 0) + 1
    assert len(falls) >= 2
    # Far above the tolerance, so precision cannot decide any of them.
    assert (-np.diff(ll)[falls - 1] > 10 * _tolerance(ll)[falls - 1]).all()
    assert halved == falls.tolist()
    reference_ll, _ = _lrate_steps("torch64", X)
    assert falls[0] == np.flatnonzero(np.diff(reference_ll) < 0)[0] + 1


# --- the shared decisions ---------------------------------------------------


def test_decrease_decision():
    prev = -3.4
    tol = schedule.FLOAT32_LL_TOL * abs(prev)
    strict = dict(is_float32=False)
    assert schedule.is_ll_decrease(np.nextafter(prev, -4), prev, **strict)
    assert not schedule.is_ll_decrease(prev, prev, **strict)
    assert not schedule.is_ll_decrease(prev - 0.9 * tol, prev, is_float32=True)
    assert schedule.is_ll_decrease(prev - 1.1 * tol, prev, is_float32=True)
    assert schedule.is_ll_decrease(
        np.nextafter(prev, -4), prev, is_float32=True, float32_ll_tol=0.0
    )
    # Near zero the tolerance is absolute, so it cannot vanish with the LL.
    assert not schedule.is_ll_decrease(-5e-7, 0.0, is_float32=True)


def test_small_gain_decision():
    tol = schedule.FLOAT32_LL_TOL * 3.4
    flat = [-3.4] * 40
    # In float64, and in float32 with a min_dll it resolves: one iteration.
    assert schedule.is_small_gain(flat[:2], 1e-9, is_float32=False)
    assert schedule.is_small_gain(flat[:2], 2 * tol, is_float32=True)
    # Below the tolerance: ceil(tol / 1e-7) = 33 iterations.
    assert not schedule.is_small_gain(flat[:33], 1e-7, is_float32=True)
    assert schedule.is_small_gain(flat[:34], 1e-7, is_float32=True)
    rising = [-3.4 + 2e-7 * i for i in range(40)]
    assert not schedule.is_small_gain(rising, 1e-7, is_float32=True)
    # A real decrease is a small gain at once, whatever the history.
    assert schedule.is_small_gain([-3.4, -3.4 - 2 * tol], 1e-9, is_float32=True)
    assert schedule.is_small_gain(flat[:2], 1e-9, is_float32=True, float32_ll_tol=0.0)


# --- the setting ------------------------------------------------------------


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
@pytest.mark.parametrize("bad", [-1e-7, float("nan"), float("inf"), True, "0", None])
def test_invalid_tolerance_is_rejected(backend, bad):
    with pytest.raises(ValueError, match="float32_ll_tol must be a finite number"):
        _model(backend, 4, 1, float32_ll_tol=bad)


@pytest.mark.parametrize("backend", FLOAT32_BACKENDS)
def test_tolerance_is_saved_and_defaults_when_absent(X, backend):
    model = _fit(backend, X[:4], 2, float32_ll_tol=np.float64(1e-5))
    state = model.state_dict()
    cls = type(model)
    assert type(state["config"]["float32_ll_tol"]) is float
    assert cls.from_state_dict(state).float32_ll_tol == 1e-5
    del state["config"]["float32_ll_tol"]  # a save from before issue #362
    assert cls.from_state_dict(state).float32_ll_tol == schedule.FLOAT32_LL_TOL


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_wrapper_passes_the_tolerance_through(X, backend):
    if backend == "mlx":
        _backend_class("mlx")
    model = AMICA(backend=backend)
    model.fit(X[:4], max_iter=2, float32_ll_tol=0.0)
    assert model.model_ is not None
    assert model.model_.float32_ll_tol == 0.0
