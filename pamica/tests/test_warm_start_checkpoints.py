"""Fixed start, warm start and periodic checkpoints on every backend (issue #312).

* ``fix_init`` starts from the reference's deterministic parameters
  (amica15.f90:747-810), so the seed has no effect and the backends agree.
* ``fit(init_state=...)`` starts a new optimization from an earlier fit's
  parameters. Without Newton or a likelihood decrease no schedule or rate has
  moved by the split, so 10 + 10 iterations must equal 20, bit for bit.
* ``fit(checkpoint_dir=..., writestep=N)`` writes that state every N iterations.
* None of this may change a default fit, compared bit for bit with the commit
  before the change.

Every fit runs on the bundled sample EEG, with no mocks (``.rules/testing.md``).
Cross-backend by design (``.rules/backend_parity.md``): PyTorch and NumPy always
run; MLX skips per test, never the module. The opt-in test at the end
(``AMICA_RUN_FORTRAN=1``) compares the fixed start with the reference binary.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from pamica import AMICA
from pamica.initialization import (
    load_init_state,
    read_state_file,
    warm_start_params,
)
from pamica.tests.pre_change import load_pre_change_package
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
N_FRAMES = 8192
SEED = 42
SPLIT = 10
# dev just before issue #312's lifecycle options.
PRE_CHANGE_COMMIT = "b62c912a76634cce22b1e15c0dbab95a8f115df5"
BACKENDS = ["torch", "numpy", "mlx"]
# The backends that write checkpoint_dir files, with their format.
SUFFIX = {"torch": ".pt", "mlx": ".npz"}
PARAMS = ("A", "W", "c", "mu", "alpha", "beta", "rho", "gm", "comp_list")

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def X() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return data.astype(np.float64)[:, :N_FRAMES]


def _require_mlx() -> None:
    mx = pytest.importorskip("mlx.core", reason="MLX not installed")
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")


def _model(backend: str, max_iter: int, package: str = "pamica", **cfg: Any) -> Any:
    """An unfitted backend; ``cfg`` uses the PyTorch and MLX names."""
    cfg = {"seed": SEED, "block_size": 1024, **cfg}
    n_models, n_mix = cfg.pop("n_models", 1), cfg.pop("n_mix", 3)
    if backend == "numpy":
        return importlib.import_module(f"{package}.numpy_impl.core").AMICA(
            num_models=n_models,
            num_mix=n_mix,
            max_iter=max_iter,
            use_tqdm=False,
            **cfg,
        )
    if backend == "mlx":
        _require_mlx()
        cls = importlib.import_module(f"{package}.mlx_impl.core").AMICAMLXNG
    else:
        cls = importlib.import_module(f"{package}.torch_impl.core").AMICATorchNG
        cfg.setdefault("device", "cpu")
    return cls(n_channels=NW, n_models=n_models, n_mix=n_mix, **cfg)


def _run(model: Any, backend: str, x: np.ndarray, max_iter: int, **fit: Any) -> Any:
    if backend == "numpy":
        return model.fit(x, **fit)
    return model.fit(x, max_iter=max_iter, verbose=False, **fit)


def _fit(backend: str, x: np.ndarray, max_iter: int, **cfg: Any) -> Any:
    fit = {
        name: cfg.pop(name)
        for name in ("init_state", "checkpoint_dir", "writestep")
        if name in cfg
    }
    return _run(_model(backend, max_iter, **cfg), backend, x, max_iter, **fit)


def _ll(model: Any) -> List[float]:
    return list(model.ll if hasattr(model, "ll") else model.ll_history)


def _array(value: Any) -> np.ndarray:
    return np.asarray(value.detach().cpu() if torch.is_tensor(value) else value).copy()


def _assert_same_params(a: Any, b: Any, names: Any = PARAMS) -> None:
    for name in names:
        np.testing.assert_array_equal(
            _array(getattr(a, name)), _array(getattr(b, name)), err_msg=name
        )


@pytest.fixture(scope="module")
def half(X) -> Any:
    """``half(backend)``: a ``SPLIT``-iteration fit, one per module, only read."""
    cache: Dict[str, Any] = {}

    def get(backend: str) -> Any:
        if backend not in cache:
            cache[backend] = _fit(backend, X, SPLIT)
        return cache[backend]

    return get


# --- fix_init -----------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_fix_init_starts_from_the_references_fixed_parameters(X, backend):
    """The values the reference's source assigns, ``mu`` included: for two
    mixtures its spacing is ±0.5, where pamica's drawn start spans -1 to 1."""
    for n_mix, mu in ((3, [-1.0, 0.0, 1.0]), (2, [-0.5, 0.5])):
        model = _model(backend, 1, fix_init=True, n_mix=n_mix, n_models=2)
        original = model._initialize_parameters
        starts: List[Dict[str, np.ndarray]] = []

        def spy() -> None:
            original()
            starts.append({name: _array(getattr(model, name)) for name in PARAMS})

        model._initialize_parameters = spy
        _run(model, backend, X, 1)

        (start,) = starts
        np.testing.assert_array_equal(start["A"], np.vstack([np.eye(NW)] * 2))
        np.testing.assert_array_equal(
            start["mu"], np.tile(np.array(mu)[:, None], (1, 2 * NW))
        )
        np.testing.assert_array_equal(start["beta"], np.ones((n_mix, 2 * NW)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_fix_init_ignores_the_seed_and_agrees_with_pytorch(X, backend):
    first = _fit(backend, X, SPLIT, fix_init=True, seed=1)
    second = _fit(backend, X, SPLIT, fix_init=True, seed=2)
    assert _ll(first) == _ll(second)
    _assert_same_params(first, second)
    assert _ll(first) != _ll(_fit(backend, X, SPLIT, seed=1))

    torch_fit = _fit("torch", X, SPLIT, fix_init=True)
    # Measured on an Apple M4 Pro: 5.9e-9 for NumPy, 3.9e-6 for float32 MLX.
    atol = 3e-5 if backend == "mlx" else 1e-7
    np.testing.assert_allclose(_ll(first), _ll(torch_fit), rtol=0, atol=atol)
    np.testing.assert_allclose(
        _array(first.A), _array(torch_fit.A), rtol=0, atol=1e-3 if atol > 1e-6 else 1e-5
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_fix_init_leaves_several_models_identical_and_says_so(X, backend, caplog):
    with caplog.at_level(logging.WARNING, logger="pamica.initialization"):
        model = _fit(backend, X, 5, fix_init=True, n_models=2)
    assert "stay identical" in caplog.text
    A = _array(model.A)
    np.testing.assert_array_equal(A[:NW], A[NW:])


@pytest.mark.parametrize("backend", BACKENDS)
def test_fix_init_refuses_best_of_n(backend):
    with pytest.raises(ValueError, match="would repeat one fit"):
        _model(backend, 1, fix_init=True, n_restarts=2)


def test_fix_init_reaches_every_backend_from_a_params_file(X, tmp_path):
    text = (SAMPLE_DIR / "input.param").read_text()
    assert "fix_init 0" in text
    path = tmp_path / "fixed.param"
    path.write_text(text.replace("fix_init 0", "fix_init 1"))
    wrapper = AMICA.from_params_file(str(path), verbose=False, device="cpu")
    wrapper.fit(X, max_iter=1)
    assert wrapper.model_ is not None and wrapper.model_.fix_init is True
    numpy_cls = importlib.import_module("pamica.numpy_impl.core").AMICA
    assert numpy_cls(params_file=str(path), use_tqdm=False, outdir=None).fix_init


# --- warm start ---------------------------------------------------------------
_CONTINUED: Dict[str, Dict[str, Any]] = {
    "one-model": {},
    "two-models": dict(n_models=2),
    "rank-reduced": dict(pcakeep=20),
}


@pytest.mark.parametrize("cfg", _CONTINUED.values(), ids=_CONTINUED.keys())
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_split_fit_equals_the_whole_fit(X, backend, cfg):
    whole = _fit(backend, X, 2 * SPLIT, **cfg)
    first = _fit(backend, X, SPLIT, **cfg)
    state = first.state_dict()
    kept = copy.deepcopy(state)
    # Another seed: nothing the resumed fit uses is drawn.
    second = _fit(backend, X, SPLIT, init_state=state, **{**cfg, "seed": 7})

    assert _ll(second) == _ll(whole)[SPLIT:]
    _assert_same_params(second, whole)
    # Better than the same number of iterations from scratch.
    assert _ll(second)[-1] > _ll(first)[-1] + 1e-3
    # The caller's state is copied, never updated in place.
    for name, value in state["params"].items():
        np.testing.assert_array_equal(_array(value), _array(kept["params"][name]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_warm_start_restores_merged_components(X, backend):
    """A merged ``comp_list`` carries over: the scan at iteration 2 merges, the
    freeze it starts ends at 5, and the split at 8 has neither."""
    cfg: Dict[str, Any] = dict(n_models=2)
    share = dict(share_comps=True, share_start=2, share_iter=50, comp_thresh=0.5)
    whole = _fit(backend, X, 14, **cfg, **share)
    state = _fit(backend, X, 8, **cfg, **share).state_dict()
    assert np.unique(_array(whole.comp_list)).size < 2 * NW  # the merge fired

    resumed = _fit(backend, X, 6, init_state=state, **cfg)
    assert _ll(resumed) == _ll(whole)[8:]
    _assert_same_params(resumed, whole)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_a_warm_start_restores_the_adaptive_density_families(X, backend):
    """The switcher finds every source of this recording super-Gaussian (code
    1), so half the codes of a real state are set to 4 by hand to show that the
    resumed fit reads the state's codes rather than its own initial 1s."""
    cfg: Dict[str, Any] = dict(pdftype=1, n_mix=1, num_kurt=0)
    state = _fit(backend, X, 5, **cfg).state_dict()
    codes = np.ones((NW, 1), dtype=np.int64)
    codes[::2] = 4
    value: Any = torch.from_numpy(codes) if backend == "torch" else codes
    as_saved = _fit(backend, X, 3, init_state=state, **cfg)
    mixed = _fit(backend, X, 3, init_state=_edited(state, pdtype=value), **cfg)
    np.testing.assert_array_equal(_array(mixed.pdtype), codes)
    np.testing.assert_array_equal(_array(as_saved.pdtype), np.ones((NW, 1)))
    assert abs(_ll(mixed)[0] - _ll(as_saved)[0]) > 1e-3


@pytest.mark.parametrize("target", BACKENDS)
@pytest.mark.parametrize("source", BACKENDS)
def test_any_backend_warm_starts_from_any_other(X, half, source, target):
    state = half(source).state_dict()
    resumed = _fit(target, X, 5, init_state=state)
    reference = _fit("torch", X, 5, init_state=state)
    np.testing.assert_allclose(
        _ll(resumed), _ll(reference), rtol=0, atol=3e-5 if target == "mlx" else 1e-7
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_warm_start_is_a_new_optimization(X, backend):
    """Schedules count from 1 again and the rates return to their constructor
    values, on a second ``fit`` of one instance too."""
    model = _model(backend, 6, do_newton=True, newt_start=4)
    _run(model, backend, X, 6)
    assert model.lrate > model.lrate0  # Newton raised it
    state = model.state_dict()
    _run(model, backend, X, 6, init_state=state)
    fresh = _fit(backend, X, 6, init_state=state, do_newton=True, newt_start=4)
    assert _ll(model) == _ll(fresh) and len(_ll(model)) == 6
    assert model.lrate == fresh.lrate


def _edited(state: dict, **params: Any) -> dict:
    return {**state, "params": {**state["params"], **params}}


def _refusals(state: dict) -> Dict[str, Any]:
    """States and fit settings no warm start can use, each with its message."""
    p = {name: _array(value) for name, value in state["params"].items()}
    nan_mu, zero_A, wild = p["mu"].copy(), p["A"].copy(), p["comp_list"].copy()
    nan_mu[0, 3], zero_A[5], wild[0, 0] = np.nan, 0.0, NW
    nan_sphere = p["sphere"].copy()
    nan_sphere[2, 2] = np.nan
    no_rho = {**state, "params": {k: v for k, v in p.items() if k != "rho"}}
    return {
        "channels": (state, dict(n=30, n_comps=30), r"32 channel.*this fit has 30"),
        "models": (state, dict(n_models=2, n_comps=64), r"1 model.*has 32, 2 and 3"),
        "mixtures": (state, dict(n_mix=2), r"3 mixture.*has 32, 1 and 2"),
        "family": (state, dict(pdftype=3), r"density families \[0\].*pdftype=3"),
        "missing": (no_rho, {}, r"missing params \['rho'\]"),
        "shape": (_edited(state, gm=np.ones(2)), {}, r"gm has shape \(2,\)"),
        "nan": (_edited(state, mu=nan_mu), {}, "mu has non-finite values"),
        "singular": (_edited(state, A=zero_A), {}, "numerically singular"),
        "ids": (_edited(state, comp_list=wild), {}, r"ids outside \[0, 32\)"),
        "float-ids": (
            _edited(state, comp_list=p["comp_list"].astype(float)),
            {},
            "expected integers",
        ),
        "version": ({**state, "format_version": 2}, {}, "format_version 2"),
        "float-version": (
            {**state, "format_version": 4.0},
            {},
            "must be an integer, got 4.0",
        ),
        "list-version": (
            {**state, "format_version": [4]},
            {},
            r"must be an integer, got \[4\]",
        ),
        # True == 1, the NumPy state's own version.
        "bool-version": (
            {**state, "backend": "numpy", "format_version": True},
            {},
            "must be an integer, got True",
        ),
        "nan-sphere": (
            _edited(state, sphere=nan_sphere),
            {},
            "sphere has non-finite values",
        ),
    }


@pytest.mark.parametrize(
    "case",
    ["channels", "models", "mixtures", "family", "missing", "shape", "nan"]
    + ["singular", "ids", "float-ids", "version"]
    + ["float-version", "list-version", "bool-version", "nan-sphere"],
)
def test_an_unusable_state_is_refused_by_name(half, case):
    fitted = half("torch")
    state, changes, message = _refusals(fitted.state_dict())[case]
    fit = dict(n=NW, n_models=1, n_mix=3, n_comps=NW, pdftype=0)
    with pytest.raises(ValueError, match=message):
        warm_start_params(
            state, sphere=_array(fitted.sphere), owner="test", **{**fit, **changes}
        )


@pytest.mark.parametrize("section", ["config", "params"])
def test_a_state_needs_its_config_and_params_as_dicts(half, section):
    """Without its config a PyTorch state would be taken for an MLX one."""
    state = half("torch").state_dict()
    absent = {name: value for name, value in state.items() if name != section}
    with pytest.raises(ValueError, match=rf"missing \['{section}'\]"):
        load_init_state(absent, n_restarts=1, owner="test")
    for value in (None, [1, 2]):
        with pytest.raises(ValueError, match=rf"its {section} is a \w+, not a dict"):
            load_init_state({**state, section: value}, n_restarts=1, owner="test")


@pytest.fixture(scope="module")
def two_model_state(X) -> dict:
    return _fit("torch", X, 2, n_models=2).state_dict()


def _legacy_layout(state: dict, backend: str) -> dict:
    """``state`` as ``backend`` stored it before issue #334, ``A`` by columns.

    An MLX state differs from a PyTorch one only in its version and in having no
    ``dtype`` in its config, so both layouts run without MLX.
    """
    A, comp_list = (_array(state["params"][name]) for name in ("A", "comp_list"))
    columns = np.empty(A.shape[::-1])
    for ids in comp_list.T:
        columns[:, ids] = A[ids, :]
    config = dict(state["config"])
    if backend == "mlx":
        del config["dtype"]
    version = {"torch": 3, "mlx": 1}[backend]
    return {**_edited(state, A=columns), "config": config, "format_version": version}


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_a_legacy_column_state_is_converted(X, two_model_state, backend):
    legacy = _legacy_layout(two_model_state, backend)
    assert legacy["params"]["A"].shape == (NW, 2 * NW)
    from_legacy = _fit("torch", X, 3, n_models=2, init_state=legacy)
    from_rows = _fit("torch", X, 3, n_models=2, init_state=two_model_state)
    assert _ll(from_legacy) == _ll(from_rows)
    _assert_same_params(from_legacy, from_rows)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_a_merged_legacy_column_state_is_refused(X, two_model_state, backend):
    legacy = _legacy_layout(two_model_state, backend)
    merged = _array(legacy["params"]["comp_list"])
    merged[0, 1] = merged[0, 0]
    with pytest.raises(ValueError, match=r"merged 1 component.*Refit it"):
        _fit("torch", X, 1, n_models=2, init_state=_edited(legacy, comp_list=merged))


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_backend_checks_its_init_state(X, half, backend, tmp_path):
    state = half("torch").state_dict()
    with pytest.raises(ValueError, match=r"this fit has 32, 2 and 3"):
        _fit(backend, X, 1, n_models=2, init_state=state)
    with pytest.raises(ValueError, match="would repeat one fit"):
        _fit(backend, X, 1, n_restarts=2, init_state=state)
    with pytest.raises(TypeError, match="init_state must be a state_dict"):
        _fit(backend, X, 1, init_state=[state])
    with pytest.raises(ValueError, match="not a state_dict"):
        _fit(backend, X, 1, init_state=state["params"])
    for name in ("absent.pt", "absent.npz"):
        with pytest.raises(FileNotFoundError):
            _fit(backend, X, 1, init_state=tmp_path / name)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_refused_init_state_leaves_no_usable_model(X, half, backend):
    """A refit that refuses its state has already dropped the earlier fit, so
    the instance must not pass for a fitted model."""
    model = _model(backend, 1)
    _run(model, backend, X, 1)
    state = half("torch").state_dict()
    bad = _edited(state, gm=np.ones(2))
    with pytest.raises(ValueError, match="gm has shape"):
        _run(model, backend, X, 1, init_state=bad)
    for output in (model.state_dict, lambda: model.transform(X)):
        with pytest.raises(RuntimeError, match="Refusing to"):
            output()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_refused_init_state_clears_the_earlier_fits_record(X, half, backend):
    model = _model(backend, 3, do_reject=True, rejstart=2, maxrej=1)
    _run(model, backend, X, 3, **({} if backend == "numpy" else {"mir_step": 1}))
    histories = ["_component_nd"]
    histories += ["ll", "nd"] if backend == "numpy" else ["ll_history", "nd_history"]
    if backend != "numpy":
        histories.append("mir_history_")
    assert model.numrej == 1 and all(len(getattr(model, h)) for h in histories)

    bad = _edited(half("torch").state_dict(), gm=np.ones(2))
    with pytest.raises(ValueError, match="gm has shape"):
        _run(model, backend, X, 3, init_state=bad)
    assert {name: len(getattr(model, name)) for name in histories} == dict.fromkeys(
        histories, 0
    )
    assert model.numrej == 0
    assert getattr(model, "n_newton_fallbacks", 0) == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_another_recordings_state_is_used_with_a_warning(X, half, backend, caplog):
    """The state's own data are silent; a different segment, whose sphere
    differs, is legitimate but reported."""
    state = half("torch").state_dict()
    with caplog.at_level(logging.WARNING, logger="pamica.initialization"):
        _fit(backend, X, 1, init_state=state)
        assert "different sphered space" not in caplog.text
        _fit(backend, X[:, : N_FRAMES // 2], 1, init_state=state)
    assert "different sphered space" in caplog.text


def test_numpy_state_dict_needs_a_usable_fit():
    with pytest.raises(RuntimeError, match="requires a fitted model"):
        _model("numpy", 1).state_dict()


# --- checkpoints --------------------------------------------------------------
def _names(directory: Path) -> List[str]:
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*.*"))


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_checkpoints_hold_the_fit_as_it_stood(X, half, backend, tmp_path):
    """Each file is the state a fit with that ``max_iter`` returns, writing them
    changes nothing, and resuming from one completes the same fit."""
    whole = _fit(backend, X, 15)
    ckpt = tmp_path / "ckpt"
    model = _fit(backend, X, 15, checkpoint_dir=ckpt, writestep=5)
    suffix = SUFFIX[backend]
    assert _names(ckpt) == [f"checkpoint_iter_{i:06d}{suffix}" for i in (5, 10, 15)]
    assert _ll(model) == _ll(whole)
    _assert_same_params(model, whole)

    path = ckpt / f"checkpoint_iter_{SPLIT:06d}{suffix}"
    loaded = AMICA.load(str(path), device="cpu" if backend == "torch" else None)
    expected = half(backend)
    assert loaded.is_fitted_ and loaded.model_ is not None
    _assert_same_params(loaded.model_, expected)
    assert loaded.ll_history_ == _ll(expected)
    assert loaded.final_ll_ == expected.final_ll_
    assert loaded.restart_lls_ == expected.restart_lls_
    np.testing.assert_array_equal(loaded.transform(X), expected.transform(X))

    resumed = _fit(backend, X, 5, init_state=path)
    assert _ll(resumed) == _ll(whole)[SPLIT:]
    _assert_same_params(resumed, whole)


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_wrapper_checkpoints_and_resumes(X, backend, tmp_path):
    if backend == "mlx":
        _require_mlx()

    def fit(max_iter: int, **kwargs: Any) -> AMICA:
        device = "cpu" if backend == "torch" else None
        amica = AMICA(verbose=False, backend=backend, device=device)
        return amica.fit(X, max_iter=max_iter, seed=SEED, block_size=1024, **kwargs)

    whole = fit(8)
    fit(4, checkpoint_dir=str(tmp_path / "ckpt"), writestep=4)
    path = tmp_path / "ckpt" / f"checkpoint_iter_000004{SUFFIX[backend]}"
    saved = tmp_path / "model.pt"
    AMICA.load(str(path)).save(str(saved))
    for source in (path, str(saved)):
        resumed = fit(4, init_state=source)
        assert resumed.ll_history_ == whole.ll_history_[4:]
        np.testing.assert_array_equal(
            resumed.get_unmixing_matrix(), whole.get_unmixing_matrix()
        )


def test_wrapper_takes_writestep_from_a_params_file(X, tmp_path, caplog):
    """``input.param`` says ``writestep 20``: with somewhere to write it applies,
    unless ``fit`` overrides it, and without it is named as not applied."""

    def fit(**kwargs: Any) -> str:
        caplog.clear()
        amica = AMICA.from_params_file(
            str(SAMPLE_DIR / "input.param"), verbose=False, device="cpu"
        )
        with caplog.at_level(logging.WARNING):
            amica.fit(X, seed=SEED, max_iter=20, block_size=8192, **kwargs)
        return caplog.text

    assert "'writestep'" not in fit(checkpoint_dir=tmp_path / "file")
    assert _names(tmp_path / "file") == ["checkpoint_iter_000020.pt"]
    fit(checkpoint_dir=tmp_path / "call", writestep=15)
    assert _names(tmp_path / "call") == ["checkpoint_iter_000015.pt"]
    assert "'writestep'" in fit()
    # Given to the call, it is a known setting that lacks only its directory.
    text = fit(writestep=10)
    assert "no checkpoints will be written" in text and "'writestep'" not in text


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_each_restart_writes_its_own_checkpoints(X, backend, tmp_path):
    _fit(backend, X, 2, n_restarts=2, checkpoint_dir=tmp_path, writestep=2)
    names = [f"restart_0{i}/checkpoint_iter_000002{SUFFIX[backend]}" for i in (0, 1)]
    assert _names(tmp_path) == names
    for index, name in enumerate(names):
        assert AMICA.load(str(tmp_path / name)).restart_seeds_ == [SEED + index]


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_checkpoints_precede_rejection_as_in_the_reference(X, backend, tmp_path):
    """``write_output`` runs before ``reject_data`` (amica15.f90:1124-1140), so
    the file of the rejecting iteration does not hold its rejection yet."""
    cfg = dict(do_reject=True, rejstart=2, maxrej=1)
    _fit(backend, X, 3, checkpoint_dir=tmp_path, writestep=1, **cfg)
    rejections = []
    for name in _names(tmp_path):
        model = AMICA.load(str(tmp_path / name)).model_
        assert model is not None
        rejections.append(model.numrej)
    assert rejections == [0, 0, 1]


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_numpy_scalar_settings_still_give_a_loadable_checkpoint(X, backend, tmp_path):
    """``torch.load(weights_only=True)`` and JSON both refuse NumPy scalars."""
    lrate = np.float64(0.1)
    _fit(backend, X, 1, lrate=lrate, checkpoint_dir=tmp_path, writestep=1)
    (name,) = _names(tmp_path)
    assert AMICA.load(str(tmp_path / name)).is_fitted_


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_a_checkpoint_that_cannot_be_written_does_not_end_the_fit(
    X, backend, tmp_path, caplog
):
    """A directory in the way makes the final rename fail for real."""
    model = _model(backend, 3)
    original = model._initialize_parameters

    def block_second_checkpoint() -> None:
        original()
        blocker = tmp_path / f"checkpoint_iter_000002{SUFFIX[backend]}"
        blocker.mkdir()
        (blocker / "keep.txt").touch()

    model._initialize_parameters = block_second_checkpoint
    with caplog.at_level(logging.ERROR, logger="pamica.initialization"):
        _run(model, backend, X, 3, checkpoint_dir=tmp_path, writestep=1)
    assert caplog.text.count("Could not write checkpoint") == 1
    assert _ll(model) == _ll(_fit(backend, X, 3))
    assert not list(tmp_path.glob(".*"))  # no partial file left behind
    assert AMICA.load(str(tmp_path / f"checkpoint_iter_000003{SUFFIX[backend]}"))


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_checkpoint_settings_are_checked_before_the_fit(X, backend, tmp_path, caplog):
    used = tmp_path / "used"
    _fit(backend, X, 1, checkpoint_dir=used, writestep=1)
    with pytest.raises(FileExistsError, match=r"already holds 1 checkpoint"):
        _fit(backend, X, 1, checkpoint_dir=used, writestep=1)
    with pytest.raises(ValueError, match="writestep must be an integer >= 0"):
        _fit(backend, X, 1, checkpoint_dir=tmp_path / "x", writestep=-1)
    for half_set in (dict(checkpoint_dir=tmp_path / "y"), dict(writestep=1)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pamica.initialization"):
            _fit(backend, X, 1, **half_set)
        assert "no checkpoints will be written" in caplog.text
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def _write_npz(path: Path, state: dict, **changes: Any) -> Path:
    """``state`` in ``AMICAMLXNG.save``'s file format, without needing MLX."""
    entries: Dict[str, Any] = {
        "format_version": 2,
        "config": json.dumps({"n_models": 1, "n_mix": 3}),
        "extra": json.dumps({}),
        **{name: _array(value) for name, value in state["params"].items()},
        **changes,
    }
    np.savez_compressed(path, **entries)
    return path


def test_a_corrupt_npz_is_refused_by_name(half, tmp_path):
    """By ``init_state`` and ``AMICA.load`` alike: both read the file here."""
    state = half("torch").state_dict()
    good = _write_npz(tmp_path / "good.npz", state)
    np.testing.assert_array_equal(
        read_state_file(good)["params"]["A"], _array(state["params"]["A"])
    )
    raw = good.read_bytes()
    flipped = bytearray(raw)
    middle = len(raw) // 2
    flipped[middle : middle + 64] = bytes(64)
    contents = {
        "empty": b"",
        "not-a-zip": b"not a zip archive",
        "truncated": raw[: len(raw) // 2],
        "damaged-member": bytes(flipped),
    }
    paths = []
    for name, content in contents.items():
        paths.append(tmp_path / f"{name}.npz")
        paths[-1].write_bytes(content)
    paths.append(_write_npz(tmp_path / "bad-json.npz", state, config="{"))
    paths.append(_write_npz(tmp_path / "number.npz", state, config=np.array(3.0)))
    for path in paths:
        for read in (read_state_file, lambda p: AMICA.load(str(p))):
            with pytest.raises(ValueError, match=f"cannot read.*{path.name}"):
                read(path)


def test_a_file_that_holds_no_state_is_refused_by_name(half, tmp_path):
    state = half("torch").state_dict()
    path = tmp_path / "listed.pt"
    torch.save([1, 2], path)
    with pytest.raises(ValueError, match=r"listed\.pt does not hold an AMICA state"):
        read_state_file(path)
    with pytest.raises(ValueError, match=r"listed\.pt'.*holds a list"):
        AMICA.load(str(path))

    no_n_mix = {k: v for k, v in state["config"].items() if k != "n_mix"}
    for config, message in (
        ([1, 2], "its config is a list"),
        (no_n_mix, r"missing \['n_mix'\]"),
        ({}, r"missing \['n_models', 'n_mix'\]"),
    ):
        path = tmp_path / "config.pt"
        torch.save({**state, "config": config}, path)
        with pytest.raises(ValueError, match=rf"config\.pt'.*{message}"):
            AMICA.load(str(path))
        path = _write_npz(tmp_path / "config.npz", state, config=json.dumps(config))
        with pytest.raises(ValueError, match=rf"config\.npz'.*{message}"):
            AMICA.load(str(path))


def test_a_saved_numpy_state_starts_a_fit_but_is_not_a_model(X, half, tmp_path):
    """It has a PyTorch state's sections, so it must not be loaded as one."""
    state = half("numpy").state_dict()
    params = {name: torch.from_numpy(v) for name, v in state["params"].items()}
    extra = {k: v for k, v in state["extra"].items() if k != "component_nd_history"}
    path = tmp_path / "numpy.pt"
    torch.save({**state, "params": params, "extra": extra}, path)
    with pytest.raises(ValueError, match=r"numpy\.pt' holds an AMICA_NumPy"):
        AMICA.load(str(path))
    assert _ll(_fit("numpy", X, 2, init_state=path)) == _ll(
        _fit("numpy", X, 2, init_state=state)
    )


# --- defaults are untouched ---------------------------------------------------
@pytest.fixture(scope="module")
def pre312(tmp_path_factory) -> Any:
    """The pamica package before this change, imported beside the live one."""
    return load_pre_change_package(
        PRE_CHANGE_COMMIT, "pamica_pre312", tmp_path_factory.mktemp("pre312")
    )


_DEFAULT_FITS: Dict[str, Dict[str, Any]] = {
    "defaults": {},
    "two-models": dict(n_models=2),
    "newton": dict(do_newton=True, newt_start=4),
    "two-mixtures": dict(n_mix=2),
    "restarts": dict(n_restarts=2),
}


@pytest.mark.parametrize("cfg", _DEFAULT_FITS.values(), ids=_DEFAULT_FITS.keys())
@pytest.mark.parametrize("backend", BACKENDS)
def test_default_fits_are_bit_identical_to_before(X, pre312, backend, cfg):
    new = _run(_model(backend, SPLIT, **cfg), backend, X, SPLIT)
    old = _run(_model(backend, SPLIT, pre312.__name__, **cfg), backend, X, SPLIT)
    assert _ll(new) == _ll(old) and len(_ll(new)) == SPLIT
    assert new.stop_reason == old.stop_reason
    _assert_same_params(new, old, (*PARAMS, "sphere", "mean"))


@pytest.mark.parametrize("backend", list(SUFFIX))
def test_default_wrapper_fits_are_bit_identical_to_before(X, pre312, backend):
    if backend == "mlx":
        _require_mlx()
    device = "cpu" if backend == "torch" else None
    new, old = (
        cls(verbose=False, backend=backend, device=device).fit(
            X, max_iter=SPLIT, seed=SEED
        )
        for cls in (AMICA, pre312.AMICA)
    )
    assert new.ll_history_ == old.ll_history_
    _assert_same_params(new.model_, old.model_)


# --- the reference binary -----------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("AMICA_RUN_FORTRAN") != "1",
    reason="opt-in Fortran-binary integration test (set AMICA_RUN_FORTRAN=1)",
)
@pytest.mark.parametrize("n_mix", [3, 2])
def test_fixed_start_matches_the_reference_binary(tmp_path, n_mix):
    """The binary, started from the fixed parameters through its ``load_*`` files.

    Its own ``fix_init 1`` cannot be the oracle: that branch leaves
    ``comp_list`` unassigned until after ``get_unmixing_matrices`` has read it
    (amica15.f90:806-810, 825, 843), so its first ``W`` is undefined.

    Measured on an Apple M4 Pro: 1e-14 or less over the first three iterations,
    then round-off grows to 7e-7 by the tenth, as it does from drawn starts
    (1e-7 to 8e-7 over seeds 1, 7 and 42).
    """
    from pamica.tests import native_oracle

    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    data = data.astype(np.float64)
    n_iter = 10
    cfg: Dict[str, Any] = dict(block_size=512, n_mix=n_mix, fix_init=True)
    start = AMICATorchNG(n_channels=NW, device="cpu", **cfg)
    start._preprocess(data)
    start._initialize_parameters()
    reference = native_oracle.run_seeded_reference(
        native_oracle.seed_from_torch(start),
        DATA_FILE,
        tmp_path,
        n_samples=FIELD,
        max_iter=n_iter,
        threads=1,
        lrate=0.1,
        block_size=512,
        do_newton=0,
        do_opt_block=0,
        do_reject=0,
        share_comps=0,
    )
    for backend in ("torch", "numpy"):
        model = _fit(backend, data, n_iter, **cfg)
        ll = np.array(_ll(model))
        np.testing.assert_allclose(ll[:3], reference.LL[:3], rtol=0, atol=1e-11)
        np.testing.assert_allclose(ll, reference.LL, rtol=0, atol=5e-6)
