"""The EEGPrep plugin: manifest, packaging and ``pop_runamica`` (issue #385).

EEGPrep is not a dependency, so the manifest checks restate the rules of its
``extension_manifest.py`` (``manifest_version`` 1). The fits run on the bundled
sample EEG recording.
"""

import importlib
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

import pamica
from pamica import AMICA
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
