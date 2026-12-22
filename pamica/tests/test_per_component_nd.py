"""Per-component gradient-norm history on every backend (issue #314).

The reference keeps the squared norm of each component's step direction in
``nd(iter,:)`` (amica15.f90:1760), reduces it to the scalar ``ndtmpsum`` its
``min_grad_norm`` stop reads (:1761), and writes the array to ``nd`` under
``write_nd``. The backends record both, as ``component_nd_history`` and
``nd_history``, and the ``AMICA`` wrapper mirrors them.

Every claim is observed on real fits of the bundled sample EEG, with no mocks
(``.rules/testing.md``); the only instrumentation is a call-recording spy that
calls straight through and the error-injection subclasses of
``test_nonfinite_stops.py``. Cross-backend by design (``.rules/backend_parity.md``):
PyTorch and NumPy always run; MLX skips per test, never the module. The opt-in
test at the end (``AMICA_RUN_FORTRAN=1``) compares with the reference binary's
own ``nd`` file.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from pamica import AMICA
from pamica.tests.pre_change import load_pre_change_package
from pamica.tests.test_nonfinite_stops import _fit as _fit_with_injected_nan
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
N_FRAMES = 8192
SEED = 42
MAX_ITER = 8
# dev just before issue #314.
PRE_CHANGE_COMMIT = "29b13a8a1f90fde0f024aef34480552d71f73c69"
BACKENDS = ["torch", "numpy", "mlx"]
WRAPPER_BACKENDS = ["torch", "mlx"]
# Newton switches on inside the short fits, so both step directions are recorded.
_CFG: Dict[str, Any] = dict(block_size=1024, do_newton=True, newt_start=4)

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def X() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return data.astype(np.float64)[:, :N_FRAMES]


def _require_mlx() -> None:
    mx = pytest.importorskip("mlx.core", reason="MLX not installed")
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")


def _model(
    backend: str, max_iter: int = MAX_ITER, package: str = "pamica", **cfg: Any
) -> Any:
    """An unfitted backend; ``cfg`` uses the PyTorch and MLX names."""
    cfg = {"seed": SEED, **_CFG, **cfg}
    n_models = cfg.pop("n_models", 1)
    if backend == "numpy":
        return importlib.import_module(f"{package}.numpy_impl.core").AMICA(
            num_models=n_models,
            num_mix=3,
            max_iter=max_iter,
            use_tqdm=False,
            writestep=10**7,
            **cfg,
        )
    if backend == "mlx":
        _require_mlx()
        cls = importlib.import_module(f"{package}.mlx_impl.core").AMICAMLXNG
    else:
        cls = importlib.import_module(f"{package}.torch_impl.core").AMICATorchNG
        cfg.setdefault("device", "cpu")
    return cls(n_channels=NW, n_models=n_models, n_mix=3, **cfg)


def _run(model: Any, backend: str, x: np.ndarray, max_iter: int = MAX_ITER) -> Any:
    if backend == "numpy":
        return model.fit(x)
    return model.fit(x, max_iter=max_iter, verbose=False)


def _ll(model: Any) -> List[float]:
    return list(model.ll if hasattr(model, "ll") else model.ll_history)


def _array(value: Any) -> np.ndarray:
    """An independent numpy copy of a backend array (torch updates in place)."""
    return np.array(value.detach().cpu() if torch.is_tensor(value) else value)


@pytest.fixture(scope="module")
def fitted(X) -> Any:
    """``fitted(backend, n_models)``: one fit each per module, only read after."""
    cache: Dict[Any, Any] = {}

    def get(backend: str, n_models: int = 1) -> Any:
        key = (backend, n_models)
        if key not in cache:
            model = _model(backend, n_models=n_models)
            _run(model, backend, X)
            cache[key] = model
        return cache[key]

    return get


def _rms(component_nd: np.ndarray, used: np.ndarray) -> np.ndarray:
    """The reference's ``ndtmpsum`` from its ``nd`` rows (amica15.f90:1761)."""
    return np.sqrt(component_nd[:, used].sum(axis=1) / (NW * used.sum()))


# --- what is recorded ---------------------------------------------------------
@pytest.mark.parametrize("n_models", [1, 2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_shape_values_and_rms(fitted, backend, n_models):
    model = fitted(backend, n_models)
    component_nd = model.component_nd_history

    assert component_nd.shape == (MAX_ITER, NW * n_models)
    assert component_nd.dtype == np.float64
    assert np.all(np.isfinite(component_nd)) and np.all(component_nd > 0.0)
    assert len(model.nd_history) == len(_ll(model)) == MAX_ITER
    np.testing.assert_allclose(
        _rms(component_nd, np.ones(NW * n_models, dtype=bool)),
        model.nd_history,
        # MLX reduces the scalar in float32.
        rtol=1e-6 if backend == "mlx" else 1e-14,
    )


def test_numpy_nd_history_is_its_nd_list(fitted):
    model = fitted("numpy")
    assert model.nd_history is model.nd


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_column_is_its_component_row_of_the_step(X, backend):
    """The RMS cannot see a wrong axis or a permuted column, so derive every
    entry from the update itself: with rescaling off, one update moves ``A`` by
    ``lrate * dAk``, and column ``k`` must be row ``k``'s squared norm."""
    model = _model(backend, max_iter=6, doscaling=False)
    original = model._update_parameters
    steps: List[np.ndarray] = []

    def spy(*args: Any) -> Any:
        before = _array(model.A)
        result = original(*args)
        steps.append((before - _array(model.A)) / model.lrate)
        return result

    model._update_parameters = spy
    _run(model, backend, X, max_iter=6)

    expected = np.array([(step**2).sum(axis=1) for step in steps])
    assert expected.shape == (6, NW)
    np.testing.assert_allclose(
        model.component_nd_history, expected, rtol=1e-3 if backend == "mlx" else 1e-9
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_merged_away_components_read_zero_and_leave_the_rms(X, backend):
    model = _model(
        backend,
        n_models=2,
        share_comps=True,
        share_start=2,
        share_iter=10,
        comp_thresh=0.5,
    )
    _run(model, backend, X)
    used = np.isin(np.arange(2 * NW), _array(model.comp_list))
    assert 0 < (~used).sum() < 2 * NW  # the merge fired

    # The scan runs at the end of iteration 2, so row 2 is the first after it.
    after = model.component_nd_history[2:]
    assert np.all(after[:, ~used] == 0.0) and np.all(after[:, used] > 0.0)
    np.testing.assert_allclose(
        _rms(after, used),
        model.nd_history[2:],
        rtol=1e-6 if backend == "mlx" else 1e-14,
    )


# --- agreement between the backends -------------------------------------------
# The backends compute the same quantity, but one mixture shape sits at rho=1,
# whose location update divides by |y| and amplifies round-off as a fit proceeds
# (test_iteration_order_native_oracle.py). So the first iteration is held to
# round-off and the later ones to bounds above the growth measured on an Apple M4
# Pro, one and two models: torch against numpy 4.7e-13 at iteration 1, 9.9e-9 or
# less through 4 and 3.2e-4 or less through 8. MLX against torch gives 2.5e-6 at
# iteration 1 and 4.1e-2 or less after it, as float32 torch does (2.6e-6, 4.1e-2).
@pytest.mark.parametrize("n_models", [1, 2])
def test_torch_and_numpy_trajectories_agree(fitted, n_models):
    actual = fitted("numpy", n_models).component_nd_history
    expected = fitted("torch", n_models).component_nd_history
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-10)
    np.testing.assert_allclose(actual[:4], expected[:4], rtol=1e-6)
    np.testing.assert_allclose(actual, expected, rtol=1e-2)


@pytest.mark.parametrize("n_models", [1, 2])
def test_mlx_trajectory_agrees_to_float32(fitted, n_models):
    actual = fitted("mlx", n_models).component_nd_history
    expected = fitted("torch", n_models).component_nd_history
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-4)
    np.testing.assert_allclose(actual, expected, rtol=0.2)


# --- lifecycle ----------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_before_a_fit(backend):
    model = _model(backend)
    assert model.nd_history == []
    assert model.component_nd_history.shape[0] == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_refit_starts_a_new_history(X, backend):
    """NumPy starts afresh only when given its restart seeds (issue #312); its
    plain refit is the next test."""
    cfg: Dict[str, Any] = {"restart_seeds": [SEED]} if backend == "numpy" else {}
    model = _model(backend, max_iter=3, **cfg)
    _run(model, backend, X, max_iter=3)
    first = model.component_nd_history
    assert first.shape == (3, NW)
    if backend == "numpy":
        model.max_iter = 2  # its fit() takes no iteration count
    _run(model, backend, X, max_iter=2)
    assert len(model.nd_history) == 2
    np.testing.assert_array_equal(model.component_nd_history, first[:2])


def test_a_plain_numpy_refit_extends_every_history_together(X):
    """A NumPy refit continues the previous fit and appends to its histories
    (``docs/guides/amica-differences.md``, issue #312), so the component rows
    must stay aligned with ``ll`` and ``nd``."""
    model = _model("numpy", max_iter=3)
    model.fit(X)
    first = model.component_nd_history
    model.fit(X)
    assert len(model.ll) == len(model.nd_history) == 6
    assert model.component_nd_history.shape == (6, NW)
    np.testing.assert_array_equal(model.component_nd_history[:3], first)
    np.testing.assert_allclose(
        _rms(model.component_nd_history, np.ones(NW, dtype=bool)),
        model.nd_history,
        rtol=1e-14,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_best_of_n_keeps_the_winning_restarts_history(X, backend):
    """Listed so that each order is covered: the winner is restored from its
    snapshot in one of the two searches and is already live in the other."""
    for seeds in ([SEED, 7], [7, SEED]):
        search = _model(backend, max_iter=3, n_restarts=2, restart_seeds=seeds)
        _run(search, backend, X, max_iter=3)
        alone = _model(backend, max_iter=3, seed=search.seed)
        _run(alone, backend, X, max_iter=3)
        assert search.nd_history == alone.nd_history
        np.testing.assert_array_equal(
            search.component_nd_history, alone.component_nd_history
        )


# --- persistence --------------------------------------------------------------
@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_state_dict_round_trip(fitted, backend):
    model = fitted(backend)
    loaded = type(model).from_state_dict(model.state_dict())
    assert loaded.nd_history == model.nd_history
    np.testing.assert_array_equal(
        loaded.component_nd_history, model.component_nd_history
    )


def test_mlx_npz_round_trip(fitted, tmp_path):
    model = fitted("mlx")
    path = str(tmp_path / "model.npz")
    model.save(path)
    loaded = type(model).load(path)
    assert loaded.nd_history == model.nd_history
    np.testing.assert_array_equal(
        loaded.component_nd_history, model.component_nd_history
    )


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_state_saved_before_the_histories_existed_loads(fitted, backend):
    model = fitted(backend)
    state = model.state_dict()
    del state["extra"]["nd_history"], state["extra"]["component_nd_history"]
    loaded = type(model).from_state_dict(state)
    assert loaded.ll_history == model.ll_history
    assert loaded.nd_history == []
    assert loaded.component_nd_history.shape == (0, NW)


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_malformed_saved_histories_are_named(fitted, backend):
    model = fitted(backend)
    state = model.state_dict()
    del state["extra"]["component_nd_history"]
    with pytest.raises(ValueError, match="malformed .* saved together"):
        type(model).from_state_dict(state)

    state = model.state_dict()
    state["extra"]["nd_history"] = state["extra"]["nd_history"][:-1]
    with pytest.raises(ValueError, match="'component_nd_history' has shape"):
        type(model).from_state_dict(state)


@pytest.mark.parametrize(
    "bad",
    ["1" * MAX_ITER, {0: 1.0}, None, [True] * MAX_ITER, ["1"] * MAX_ITER],
    ids=["string", "dict", "none", "bool-items", "string-items"],
)
@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_saved_nd_history_must_be_a_list_of_numbers(fitted, backend, bad):
    """The strings and the bools have the right length, so only the type check
    can refuse them."""
    model = fitted(backend)
    state = model.state_dict()
    state["extra"]["nd_history"] = bad
    with pytest.raises(ValueError, match="'nd_history' must be a list of numbers"):
        type(model).from_state_dict(state)


@pytest.mark.parametrize("shape", [(0, 99), (2, 0), (0, 3, 5)])
@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_malformed_empty_component_history_is_named(fitted, backend, shape):
    model = fitted(backend)
    state = model.state_dict()
    state["extra"]["nd_history"] = []
    state["extra"]["component_nd_history"] = np.empty(shape)
    with pytest.raises(ValueError, match="'component_nd_history' has shape"):
        type(model).from_state_dict(state)


@pytest.mark.parametrize("empty", [[], np.empty((0, NW))], ids=["list", "array"])
@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_empty_saved_histories_load(fitted, backend, empty):
    """Both forms an empty history is saved in: MLX nested lists, torch array."""
    model = fitted(backend)
    state = model.state_dict()
    state["extra"]["nd_history"] = []
    state["extra"]["component_nd_history"] = empty
    loaded = type(model).from_state_dict(state)
    assert loaded.nd_history == []
    assert loaded.component_nd_history.shape == (0, NW)


# --- the AMICA wrapper --------------------------------------------------------
def _wrapper(backend: str) -> AMICA:
    if backend == "mlx":
        _require_mlx()
        return AMICA(backend="mlx", verbose=False)
    return AMICA(device="cpu", verbose=False)


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_wrapper_exposes_and_persists_the_histories(X, fitted, backend, tmp_path):
    model = _wrapper(backend)
    assert model.nd_history_ is None and model.component_nd_history_ is None

    model.fit(X, max_iter=MAX_ITER, seed=SEED, **_CFG)
    assert model.nd_history_ == fitted(backend).nd_history
    assert model.component_nd_history_ is not None
    np.testing.assert_array_equal(
        model.component_nd_history_, fitted(backend).component_nd_history
    )

    path = str(tmp_path / "model.pt")
    model.save(path)
    loaded = AMICA.load(path)
    assert loaded.nd_history_ == model.nd_history_
    assert loaded.component_nd_history_ is not None
    np.testing.assert_array_equal(
        loaded.component_nd_history_, model.component_nd_history_
    )


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_wrapper_histories_are_none_after_a_degenerate_fit(X, backend):
    """The issue #50 contract, on a refit, so stale values would show."""
    model = _wrapper(backend)
    model.fit(X, max_iter=2, seed=SEED, **_CFG)
    assert model.nd_history_ is not None
    bad = X.copy()
    bad[0, 0] = np.nan
    model.fit(bad, max_iter=2, seed=SEED, **_CFG)
    assert model.converged_ is False
    assert model.nd_history_ is None and model.component_nd_history_ is None


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_wrapper_hides_the_histories_a_degenerate_backend_recorded(
    X, backend, tmp_path
):
    """The NaN data above stops a fit before it records a norm. A non-finite
    direction stops it after, so here the backend has a history, kept on
    ``model_`` for debugging, and only the degenerate stop hides it."""
    model = _wrapper(backend)
    model.fit(X, max_iter=2, seed=SEED, **_CFG)
    assert model.nd_history_ is not None

    degenerate = _fit_with_injected_nan(
        backend, X, "dAk", at=2, max_iter=4, tmp_path=tmp_path
    )
    assert degenerate.stop_reason == "nan_direction"
    model.model_ = degenerate
    model._mirror_backend()
    assert model.converged_ is False
    assert len(degenerate.nd_history) == 3
    assert degenerate.component_nd_history.shape == (3, NW)
    assert model.nd_history_ is None and model.component_nd_history_ is None


@pytest.mark.parametrize("backend", WRAPPER_BACKENDS)
def test_wrapper_histories_are_none_for_an_older_save(X, backend, tmp_path):
    model = _wrapper(backend)
    model.fit(X, max_iter=2, seed=SEED, **_CFG)
    path = str(tmp_path / "model.pt")
    model.save(path)
    payload = torch.load(path, weights_only=True)
    extra = payload["backend"]["extra"]
    del extra["nd_history"], extra["component_nd_history"]
    torch.save(payload, path)

    loaded = AMICA.load(path)
    assert loaded.is_fitted_ and loaded.ll_history_ == model.ll_history_
    assert loaded.nd_history_ is None and loaded.component_nd_history_ is None


# --- recording changes no fit -------------------------------------------------
@pytest.fixture(scope="module")
def pre314(tmp_path_factory) -> Any:
    """The pamica package before this change, imported beside the live one."""
    return load_pre_change_package(
        PRE_CHANGE_COMMIT, "pamica_pre314", tmp_path_factory.mktemp("pre314")
    )


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        dict(n_models=2),
        # Stops on the gradient norm, so the stop iteration is compared too.
        dict(min_nd=1.5e-2),
    ],
    ids=["one-model", "two-models", "grad-norm-stop"],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_fits_are_bit_identical_to_before(X, pre314, backend, cfg):
    max_iter = 30 if "min_nd" in cfg else MAX_ITER
    new, old = (
        _model(backend, max_iter=max_iter, package=package, **cfg)
        for package in ("pamica", pre314.__name__)
    )
    _run(new, backend, X, max_iter=max_iter)
    _run(old, backend, X, max_iter=max_iter)

    if "min_nd" in cfg:
        assert 1 < len(_ll(new)) < max_iter
    assert _ll(new) == _ll(old)
    assert new.stop_reason == old.stop_reason
    if backend == "numpy":
        assert new.nd == old.nd
    else:
        assert new._ndtmpsum == old._ndtmpsum
    for name in ("A", "W", "c", "mu", "alpha", "beta", "rho", "gm"):
        np.testing.assert_array_equal(
            _array(getattr(new, name)), _array(getattr(old, name)), err_msg=name
        )


# --- the reference binary -----------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("AMICA_RUN_FORTRAN") != "1",
    reason="opt-in Fortran-binary integration test (set AMICA_RUN_FORTRAN=1)",
)
@pytest.mark.parametrize("n_models", [1, 2])
def test_matches_the_reference_nd_file(tmp_path, n_models):
    """Same start, same settings: the binary's ``nd`` file, element by element.

    Measured on an Apple M4 Pro for PyTorch: 1.3e-13 relative at the first
    iteration, growing with the trajectories' round-off to at most 7.3e-9 by the
    fourth. The bound leaves room for the sphere's own round-off (issue #369).
    """
    from pamica.tests import native_oracle

    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    data = data.astype(np.float64)
    n_iter = 4
    cfg: Dict[str, Any] = dict(
        n_models=n_models, block_size=512, lrate=0.05, do_newton=False
    )

    start = AMICATorchNG(n_channels=NW, seed=SEED, device="cpu", **cfg)
    start._preprocess(data)
    start._initialize_parameters()
    native_oracle.run_seeded_reference(
        native_oracle.seed_from_torch(start),
        DATA_FILE,
        tmp_path,
        n_samples=FIELD,
        max_iter=n_iter,
        threads=1,
        lrate=0.05,
        block_size=512,
        do_newton=0,
        do_opt_block=0,
        do_reject=0,
        share_comps=0,
        write_nd=1,
    )
    # nd(max_iter, num_comps), column-major (amica15.f90:2399-2400).
    reference = np.fromfile(tmp_path / "out" / "nd", dtype="<f8").reshape(
        (n_iter, NW * n_models), order="F"
    )

    for backend in ("torch", "numpy"):
        model = _model(backend, max_iter=n_iter, **cfg)
        _run(model, backend, data, max_iter=n_iter)
        history = model.component_nd_history
        np.testing.assert_allclose(history[0], reference[0], rtol=1e-10)
        np.testing.assert_allclose(history, reference, rtol=1e-6)
