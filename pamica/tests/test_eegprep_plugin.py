"""The EEGPrep plugin: manifest, packaging and ``pop_runamica`` (issue #385).

EEGPrep is not a dependency, so the manifest checks restate the rules of its
``extension_manifest.py`` (``manifest_version`` 1). The fits run on the bundled
sample EEG recording.
"""

import importlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import zipfile
from copy import deepcopy
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.io
import torch

import pamica
from pamica import AMICA, DegenerateFitError
from pamica.eegprep_plugin import pop_runamica
from pamica.validate import load_sample_data

PACKAGE = Path(pamica.__file__).parent
ROOT = PACKAGE.parent
NW, PNTS, TRIALS = 32, 256, 32
FIT: dict[str, Any] = {"max_iter": 5, "seed": 42, "verbose": False}

NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
TARGET = re.compile(r"^([A-Za-z_][\w.]*):([A-Za-z_]\w*)$")


# --- manifest and packaging --------------------------------------------------


def test_manifest_follows_the_eegprep_rules():
    manifest = json.loads((PACKAGE / "eeglab_plugin.json").read_text("utf-8"))
    assert manifest["manifest_version"] == 1
    assert NAME.match(manifest["name"])
    assert manifest["display_name"] == "pAMICA"
    assert manifest["description"]
    assert [f["name"] for f in manifest["functions"]] == ["pop_runamica"]
    for function in manifest["functions"]:
        assert NAME.match(function["name"])
        target = TARGET.match(function["target"])
        assert target is not None
        module, attribute = target.groups()
        assert module.startswith("pamica.")
        assert callable(getattr(importlib.import_module(module), attribute))
        assert isinstance(function["menu"], list) and function["menu"]
        assert all(isinstance(part, str) and part for part in function["menu"])
        assert isinstance(function["label"], str) and function["label"]
        assert function["kind"] in ("process", "import", "export")
        help_file = PACKAGE / "help" / f"{function['name']}.md"
        assert help_file.read_text("utf-8").strip()


def test_entry_point_names_the_manifest():
    entries = [
        entry
        for entry in metadata.entry_points(group="eeglab.plugins")
        if entry.name == "pamica"
    ]
    assert [entry.value for entry in entries] == ["pamica:eeglab_plugin.json"]


def test_wheel_ships_the_plugin(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH")
    if not (ROOT / "pyproject.toml").exists():
        pytest.skip("not a source checkout")
    # Build from a copy, so that setuptools' build/ stays out of the repository.
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, src / name)
    shutil.copytree(
        PACKAGE,
        src / "pamica",
        ignore=shutil.ignore_patterns("__pycache__", "tests", "amica15mac"),
    )
    out = tmp_path / "dist"
    build = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out), str(src)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        (entry_points,) = [n for n in names if n.endswith("/entry_points.txt")]
        text = archive.read(entry_points).decode()
    assert {
        "pamica/eeglab_plugin.json",
        "pamica/eegprep_plugin.py",
        "pamica/help/pop_runamica.md",
    } <= names
    assert "[eeglab.plugins]\npamica = pamica:eeglab_plugin.json" in text


def test_import_pamica_does_not_load_the_plugin():
    code = (
        "import sys, pamica\n"
        "assert 'pamica.eegprep_plugin' not in sys.modules\n"
        "import pamica.eegprep_plugin\n"
        "assert 'eegprep' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr


# --- pop_runamica on the sample recording ------------------------------------


@pytest.fixture(scope="module")
def continuous() -> dict:
    """The first ``PNTS * TRIALS`` samples as a continuous EEGLAB-style dataset."""
    data = load_sample_data()[0][:, : PNTS * TRIALS]
    return {
        "setname": "eeglab_data",
        "data": data,
        "nbchan": NW,
        "pnts": PNTS * TRIALS,
        "trials": 1,
        "etc": {"note": "kept"},
    }


@pytest.fixture(scope="module")
def epoched(continuous) -> dict:
    """The same samples cut into ``TRIALS`` consecutive epochs."""
    epochs = np.split(continuous["data"], TRIALS, axis=1)
    data = np.stack(epochs, axis=2)
    return {**continuous, "data": data, "pnts": PNTS, "trials": TRIALS}


def _options(backend: str) -> dict[str, Any]:
    """Fit options of ``backend``, or skip where it cannot run."""
    if backend == "torch":
        return {**FIT, "device": "cpu"}
    core = pytest.importorskip("pamica.mlx_impl.core", reason="MLX not installed")
    if core.mx.default_device().type != core.mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")
    return {**FIT, "backend": "mlx"}


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("kind", ["continuous", "epoched"])
def test_fills_the_ica_fields(kind, backend, request):
    options = _options(backend)
    EEG = request.getfixturevalue(kind)
    before = deepcopy(EEG)

    out = pop_runamica(EEG, **options)

    # The caller's dataset is untouched, and its other fields carry over.
    assert EEG.keys() == before.keys()
    assert EEG["etc"] == before["etc"]
    np.testing.assert_array_equal(EEG["data"], before["data"])
    np.testing.assert_array_equal(out["data"], before["data"])
    assert out["setname"] == "eeglab_data" and out["etc"]["note"] == "kept"

    weights, sphere, maps = (out[k] for k in ("icaweights", "icasphere", "icawinv"))
    assert weights.shape == sphere.shape == maps.shape == (NW, NW)
    for matrix in (weights, sphere, maps):
        assert np.isfinite(matrix).all()
    np.testing.assert_allclose(weights @ sphere @ maps, np.eye(NW), atol=1e-8)
    np.testing.assert_array_equal(out["icachansind"], np.arange(NW))
    # Left for eeg_checkset, which scales the components only when it is empty.
    assert out["icaact"].size == 0

    record = out["etc"]["amica"]
    assert record["backend"] == backend
    assert (record["n_models"], record["n_mixtures"]) == (1, 3)
    assert record["converged"] is True and record["stop_reason"] == "max_iter"
    assert np.isfinite(record["final_ll"])
    np.testing.assert_allclose(record["gm"], [1.0], atol=1e-6)
    for name in ("alpha", "mu", "sbeta", "rho"):
        assert record[name].shape == (3, NW, 1)
        assert np.isfinite(record[name]).all()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_matches_the_wrapper_in_variance_order(continuous, backend):
    options = _options(backend)
    out = pop_runamica(continuous, **options)

    model = AMICA(backend=backend, device=options.get("device"), verbose=False)
    model.fit(continuous["data"].astype(np.float64), max_iter=5, seed=42)
    order = model.variance_order()
    assert not np.array_equal(order, np.arange(NW))  # the reordering does something
    np.testing.assert_allclose(
        out["icaweights"], model.get_unmixing_matrix()[order], rtol=1e-6
    )
    np.testing.assert_array_equal(out["icasphere"], model.get_sphere())
    record = out["etc"]["amica"]
    np.testing.assert_allclose(
        record["rho"][:, :, 0], model.get_rho()[:, order], rtol=1e-6
    )
    assert record["final_ll"] == pytest.approx(model.final_ll_, abs=1e-6)


def test_epochs_are_joined_in_time_order(continuous, epoched):
    """Cutting a recording into consecutive epochs does not change its samples,
    so the fit is bit-identical. Samples in another order would sum to different
    round-off, which the exact comparison detects."""
    options = _options("torch")
    whole = pop_runamica(continuous, **options)
    cut = pop_runamica(epoched, **options)
    np.testing.assert_array_equal(cut["icaweights"], whole["icaweights"])


def test_pcakeep_gives_fewer_components(continuous):
    out = pop_runamica(continuous, pcakeep=10, **_options("torch"))
    assert out["icaweights"].shape == (10, 10)
    assert out["icasphere"].shape == (10, NW)
    assert out["icawinv"].shape == (NW, 10)
    np.testing.assert_array_equal(out["icachansind"], np.arange(NW))
    product = out["icaweights"] @ out["icasphere"] @ out["icawinv"]
    np.testing.assert_allclose(product, np.eye(10), atol=1e-8)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_multi_model_record_reproduces_every_model(continuous, backend):
    options = _options(backend)
    out = pop_runamica(continuous, n_models=2, **options)
    record = out["etc"]["amica"]
    assert record["gm"][0] >= record["gm"][1]
    np.testing.assert_allclose(record["gm"].sum(), 1.0, atol=1e-6)
    np.testing.assert_array_equal(out["icaweights"], record["W"][:, :, 0])

    X = continuous["data"].astype(np.float64)
    model = AMICA(
        n_models=2, backend=backend, device=options.get("device"), verbose=False
    )
    model.fit(X, max_iter=5, seed=42)
    gm = np.array([model.model_probability(X)[h].mean() for h in range(2)])
    centered = out["icasphere"] @ (X - record["data_mean"][:, None])
    for position, h in enumerate(np.argsort(-gm)):
        order = model.variance_order(int(h))
        sources = record["W"][:, :, position] @ (
            centered - record["c"][:, position, None]
        )
        expected = model.transform(X, model_idx=int(h))[order]
        np.testing.assert_allclose(sources, expected, atol=1e-3)
        np.testing.assert_allclose(
            record["rho"][:, :, position], model.get_rho(int(h))[:, order], rtol=1e-6
        )


def test_command_repeats_the_run(continuous):
    """``return_com=True``, which EEGPrep's menus and console pass, returns a
    command that gives the same decomposition."""
    out, command = pop_runamica(
        continuous, lrate=0.05, return_com=True, **_options("torch")
    )
    assert command.startswith("EEG = pop_runamica(EEG, ")
    namespace = {"EEG": continuous, "pop_runamica": pop_runamica}
    exec(command, namespace)
    np.testing.assert_allclose(
        namespace["EEG"]["icaweights"], out["icaweights"], rtol=1e-9
    )


def test_replaces_an_earlier_decomposition(continuous):
    earlier = {
        **continuous,
        "icaweights": np.eye(NW),
        "etc": {"ic_classification": {"ICLabel": {}}, "amica": {}, "note": "kept"},
    }
    out = pop_runamica(earlier, **_options("torch"))
    assert set(out["etc"]) == {"note", "amica"}
    assert out["etc"]["amica"]["stop_reason"] == "max_iter"
    assert "ic_classification" in earlier["etc"]

    # EEGLAB's empty ``etc`` loads as an empty array.
    out = pop_runamica({**continuous, "etc": np.array([])}, **_options("torch"))
    assert set(out["etc"]) == {"amica"}


def test_rejects_data_that_is_not_2d_or_3d(continuous):
    with pytest.raises(ValueError, match="n_channels, n_times, n_trials"):
        pop_runamica({"data": continuous["data"][0]})


# --- how the fit ran ---------------------------------------------------------

# Settings away from their defaults, on which samples are rejected and the
# rank is reduced.
TUNED: dict[str, Any] = {
    "max_iter": 6,
    "n_mixtures": 2,
    "do_newton": True,
    "newt_start": 2,
    "do_reject": True,
    "maxrej": 2,
    "pcakeep": 20,
    "lrate": 0.05,
    "block_size": 2048,
    "restart_seeds": [7, 8],
    "n_restarts": 2,
}


@pytest.fixture
def fitted_models(monkeypatch) -> list[AMICA]:
    """Every model that ``AMICA.fit``, which runs unchanged, has fitted."""
    models: list[AMICA] = []
    fit = AMICA.fit

    def spy(self, *args, **kwargs):
        models.append(self)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(AMICA, "fit", spy)
    return models


def _is_absent(value) -> bool:
    return isinstance(value, np.ndarray) and value.size == 0


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_says_how_the_fit_ran(continuous, backend, fitted_models):
    out = pop_runamica(continuous, **{**_options(backend), **TUNED})
    record = out["etc"]["amica"]
    (model,) = fitted_models
    fitted: Any = model.model_

    assert record["version"] == pamica.__version__
    if backend == "torch":
        assert record["torch"] == torch.__version__
        assert (record["dtype"], record["device"]) == ("float64", "cpu")
        assert fitted.A.dtype == torch.float64 and fitted.A.device.type == "cpu"
    else:
        assert _is_absent(record["torch"])
        assert (record["dtype"], record["device"]) == ("float32", "gpu")

    # The winning restart's seed; the constructor's, 42, is in the settings.
    best = int(np.argmax(model.restart_lls_))
    assert record["seed"] == [7, 8][best]
    assert record["settings"]["seed"] == 42

    assert record["n_iter"] == 6 == len(model.ll_history_)
    assert record["ll_history"].dtype == np.float64
    np.testing.assert_array_equal(record["ll_history"], model.ll_history_)
    assert record["final_ll"] == record["ll_history"][-1]  # no restore here
    assert record["rank"] == 20 == out["icaweights"].shape[0]

    assert record["rejection_passes"] == fitted.numrej > 0
    assert record["n_good_samples"] == np.array(fitted.good_idx).size
    assert record["n_rejected_samples"] > 0
    total = record["n_good_samples"] + record["n_rejected_samples"]
    assert total == continuous["data"].shape[1]


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_of_a_fit_without_rejection_or_seed(epoched, backend):
    options: dict[str, Any] = {**_options(backend), "seed": None}
    record = pop_runamica(epoched, **options)["etc"]["amica"]
    assert _is_absent(record["seed"])
    assert record["rank"] == NW
    assert record["rejection_passes"] == record["n_rejected_samples"] == 0
    assert record["n_good_samples"] == PNTS * TRIALS


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_settings_hold_every_setting_of_the_fit(continuous, backend, fitted_models):
    """The constructor's signature is the list of settings, so one added to a
    backend but missing here fails; both backends give the same names."""
    options = _options(backend)
    default = pop_runamica(continuous, **options)["etc"]["amica"]["settings"]
    signature = inspect.signature(type(fitted_models[0].model_)).parameters
    expected = {
        name: parameter.default
        for name, parameter in signature.items()
        if name not in ("n_channels", "n_mix", "device", "dtype")
    }
    expected |= {"n_mixtures": 3, "max_iter": 5, "seed": 42}
    expected |= {"mir_step": 0, "init_state": False}
    assert default.keys() == expected.keys()
    for name, value in expected.items():
        if value is None:
            assert _is_absent(default[name]), name
        else:
            assert default[name] == value, name
            assert type(default[name]) is type(value), name

    # What the backend itself saves as its configuration, annealed rates undone.
    fitted: Any = fitted_models[0].model_
    config = fitted.state_dict()["config"]
    for name in default.keys() & config.keys():
        np.testing.assert_array_equal(
            default[name], [] if config[name] is None else config[name], err_msg=name
        )

    tuned = pop_runamica(continuous, **{**options, **TUNED})["etc"]["amica"]
    for name, value in TUNED.items():
        np.testing.assert_array_equal(tuned["settings"][name], value, err_msg=name)
    assert isinstance(tuned["settings"]["restart_seeds"], np.ndarray)


def test_settings_repeat_the_run(continuous):
    options = {**_options("torch"), **TUNED}
    out = pop_runamica(continuous, **options)
    settings: dict[str, Any] = {
        name: None if _is_absent(value) else value
        for name, value in out["etc"]["amica"]["settings"].items()
    }
    assert settings.pop("init_state") is False
    again = pop_runamica(continuous, device="cpu", verbose=False, **settings)
    np.testing.assert_allclose(again["icaweights"], out["icaweights"], rtol=1e-9)


def test_settings_flag_a_warm_start(continuous, fitted_models):
    pop_runamica(continuous, **_options("torch"))
    fitted: Any = fitted_models[0].model_
    out = pop_runamica(continuous, init_state=fitted.state_dict(), **_options("torch"))
    record = out["etc"]["amica"]
    assert record["settings"]["init_state"] is True
    # The start did not come from the seed, so only the settings name it.
    assert _is_absent(record["seed"]) and record["settings"]["seed"] == 42


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_a_fixed_start_has_no_seed(continuous, backend):
    out = pop_runamica(continuous, fix_init=True, **_options(backend))
    record = out["etc"]["amica"]
    assert record["settings"]["fix_init"] is True
    assert _is_absent(record["seed"]) and record["settings"]["seed"] == 42


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_a_sequence_as_seed_is_recorded(continuous, backend, tmp_path):
    """NumPy's ``RandomState``, which draws the start, takes one too."""
    options: dict[str, Any] = {**_options(backend), "seed": [1, 2]}
    record = pop_runamica(continuous, **options)["etc"]["amica"]
    path = tmp_path / "saved.set"
    scipy.io.savemat(path, {"amica": record}, appendmat=False)
    loaded = scipy.io.loadmat(path, simplify_cells=True)["amica"]
    for saved in (record, loaded):
        for seed in (saved["seed"], saved["settings"]["seed"]):
            assert isinstance(seed, np.ndarray)
            np.testing.assert_array_equal(seed, [1, 2])


def test_a_bit_generator_as_seed_is_recorded_by_name(continuous):
    """Its text holds a memory address, which would differ on every run."""
    options: dict[str, Any] = {**_options("torch"), "seed": np.random.MT19937(3)}
    record = pop_runamica(continuous, **options)["etc"]["amica"]
    assert record["seed"] == record["settings"]["seed"] == "MT19937"


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_of_a_fit_that_stops_early(continuous, backend, fitted_models):
    options: dict[str, Any] = {**_options(backend), "max_iter": 20}
    record = pop_runamica(continuous, min_nd=10.0, **options)["etc"]["amica"]
    assert record["stop_reason"] == "grad_norm"
    assert record["n_iter"] == 2 and record["settings"]["max_iter"] == 20
    np.testing.assert_array_equal(record["ll_history"], fitted_models[0].ll_history_)
    assert record["ll_history"].shape == (2,)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_of_a_restored_best_iterate(continuous, backend, fitted_models):
    """A step this large overshoots, so ``keep_best`` returns an earlier
    iterate, while the history stays the whole trajectory."""
    short = {**continuous, "data": continuous["data"][:, :4096]}
    options: dict[str, Any] = {**_options(backend), "max_iter": 8}
    options |= {"lrate": 10.0, "lratefact": 0.9, "minlrate": 1e-12}
    record = pop_runamica(short, **options)["etc"]["amica"]
    history = record["ll_history"]
    assert record["n_iter"] == 8 and history.shape == (8,)
    np.testing.assert_array_equal(history, fitted_models[0].ll_history_)
    assert record["final_ll"] == history.max() > history[-1]


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_settings_keep_the_starting_rates(continuous, backend, fitted_models):
    """Overshoots right after the Newton start make the fit lower all three."""
    rates = {"lrate": 10.0, "newtrate": 1.0, "rholrate": 0.05}
    short = {**continuous, "data": continuous["data"][:, :4096]}
    options: dict[str, Any] = {**_options(backend), **rates, "max_iter": 12}
    options |= {"do_newton": True, "newt_start": 3, "maxdecs": 1}
    options |= {"lratefact": 0.9, "minlrate": 1e-12}
    settings = pop_runamica(short, **options)["etc"]["amica"]["settings"]
    for name, start in rates.items():
        assert getattr(fitted_models[0].model_, name) < start, name
        assert settings[name] == start, name


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_of_two_models_with_rejection(continuous, backend, fitted_models):
    options: dict[str, Any] = {**_options(backend), "n_models": 2, "do_reject": True}
    out = pop_runamica(continuous, **options)
    record = out["etc"]["amica"]
    fitted: Any = fitted_models[0].model_
    assert record["n_models"] == record["settings"]["n_models"] == 2
    assert record["rank"] == NW  # per model
    assert record["W"].shape == (NW, NW, 2)
    assert record["seed"] == 42 and record["n_iter"] == len(record["ll_history"]) == 5
    assert record["rejection_passes"] == fitted.numrej == 1
    n_good = np.array(fitted.good_idx).size
    assert 0 < n_good < PNTS * TRIALS
    assert record["n_good_samples"] == n_good
    assert record["n_rejected_samples"] == PNTS * TRIALS - n_good


@pytest.mark.parametrize("tuned", [False, True])
@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_record_survives_a_save(continuous, backend, tuned, tmp_path):
    """EEGPrep writes a ``.set`` file with ``scipy.io.savemat``. MATLAB has no
    zero-dimensional or one-dimensional arrays, so shapes are compared after
    ``simplify_cells``; flags come back as 0 or 1."""
    options = {**_options(backend), **(TUNED if tuned else {})}
    record = pop_runamica(continuous, **options)["etc"]["amica"]
    path = tmp_path / "saved.set"
    scipy.io.savemat(path, {"etc": {"amica": record}}, appendmat=False)
    loaded = scipy.io.loadmat(path, simplify_cells=True)["etc"]["amica"]

    def check(saved: dict, reloaded: dict) -> None:
        assert saved.keys() == reloaded.keys()
        for name, value in saved.items():
            if isinstance(value, dict):
                check(value, reloaded[name])
            else:
                np.testing.assert_array_equal(
                    reloaded[name], np.squeeze(value), err_msg=name
                )

    check(record, loaded)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_degenerate_fit_raises_the_named_error(continuous, backend, fitted_models):
    """A learning rate this large makes a real fit diverge."""
    with pytest.raises(RuntimeError, match="fit ended degenerate") as caught:
        pop_runamica(continuous, lrate=1e50, **_options(backend))
    assert type(caught.value) is DegenerateFitError
    (model,) = fitted_models
    assert caught.value.stop_reason == model.stop_reason_ == "nan_params"


def test_singular_fit_raises_the_named_error(continuous, fitted_models):
    """In float32 a step this large makes PyTorch's matrix inversion raise in
    the middle of the fit."""
    short = {**continuous, "data": continuous["data"][:, :4096]}
    options: dict[str, Any] = {
        **_options("torch"),
        "lrate": 1e20,
        "dtype": torch.float32,
    }
    before = deepcopy(short)
    with pytest.raises(DegenerateFitError, match="ended degenerate") as caught:
        pop_runamica(short, **options)
    assert caught.value.stop_reason == "restart_error"
    cause = caught.value.__cause__
    assert isinstance(cause, torch.linalg.LinAlgError)
    assert str(cause) in str(caught.value)
    assert short.keys() == before.keys() and short["etc"] == before["etc"]
    # The wrapper's own fit still raises what the backend raised.
    with pytest.raises(torch.linalg.LinAlgError):
        AMICA(device="cpu", verbose=False).fit(
            short["data"], max_iter=5, seed=42, lrate=1e20, dtype=torch.float32
        )


def test_an_unrelated_linear_algebra_error_keeps_its_name(continuous, monkeypatch):
    """Raised for real, from a fit that recorded no degenerate stop."""

    def preprocess(self, X):
        return torch.linalg.inv(torch.zeros(2, 2))

    monkeypatch.setattr(pamica.AMICATorchNG, "_preprocess", preprocess)
    with pytest.raises(torch.linalg.LinAlgError):
        pop_runamica(continuous, **_options("torch"))
