"""The packaged sample data and ``python -m pamica.validate`` (issue #363).

The wheel ships the sample EEG recording and its parameter files, so the
validation harness runs from an installed pamica; the 13.7 MB reference binary
stays in the source repository. The wheel tests build the real wheel from a copy
of the source tree (``uv build``) and run the harness from its unpacked files.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import zipfile
from importlib.resources import files
from pathlib import Path

import pytest

import pamica.validate as validate
from pamica import DegenerateFitError

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "validate_implementations.py"
SAMPLE_FILES = {
    "ATTRIBUTION.md",
    "eeglab_data.fdt",
    "eeglab_data.set",
    "input.param",
    "sample_params.json",
}
MAX_WHEEL_BYTES = 6_000_000


def _run(args, cwd, **env):
    return subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )


# --- the module and its compatibility wrapper --------------------------------


def test_sample_data_is_a_package_resource():
    sample = files("pamica.sample_data")
    for name in SAMPLE_FILES:
        assert sample.joinpath(name).is_file(), name
    # 32 channels x 30504 samples of float32.
    assert len(sample.joinpath("eeglab_data.fdt").read_bytes()) == 32 * 30504 * 4
    data, params = validate.load_sample_data()
    assert data.shape == (32, 30504) == (params["data_dim"], params["field_dim"][0])


def test_module_help(tmp_path):
    result = _run(["-m", "pamica.validate", "--help"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage: python -m pamica.validate ")
    for flag in ("--backend", "--skip-fortran", "--native-engine", "--fortran-binary"):
        assert flag in result.stdout


def test_wrapper_script_runs_the_same_cli(tmp_path):
    result = _run([WRAPPER, "--help"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage: validate_implementations.py ")
    assert "--backend" in result.stdout


def test_wrapper_reexports_the_harness():
    """Every public name, and the two private ones other code in the repository
    imports, is still importable from ``validate_implementations`` and is the
    packaged object rather than a copy."""
    spec = importlib.util.spec_from_file_location("wrapper_under_test", WRAPPER)
    assert spec is not None and spec.loader is not None
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)

    public = [name for name in vars(validate) if not name.startswith("_")]
    assert {"main", "run_backend", "run_fortran_amica", "LEGACY_BINARY"} <= set(public)
    for name in [*public, "_NG_PARAMS", "_run_wrapper_amica"]:
        assert getattr(wrapper, name) is getattr(validate, name), name


def test_accepted_keys_without_the_fortran_source(tmp_path, monkeypatch):
    """A wheel has no ``amica15.f90``; the keyword tables then give the same set
    as the source, so unsupported settings are still reported."""
    if not validate._REFERENCE_SOURCE.exists():
        pytest.skip("no bundled amica15.f90 to compare against")
    parsed = validate.fortran_accepted_keys()
    monkeypatch.setattr(validate, "_REFERENCE_SOURCE", tmp_path / "amica15.f90")
    assert validate.fortran_accepted_keys() == parsed


# --- the wheel ---------------------------------------------------------------


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    """The wheel ``uv build`` makes from a copy of the source tree, so that
    setuptools leaves its ``build/`` directory out of the repository."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH")
    if not (ROOT / "pyproject.toml").exists():
        pytest.skip("not a source checkout")
    src = tmp_path_factory.mktemp("wheel_src")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, src / name)
    shutil.copytree(
        ROOT / "pamica", src / "pamica", ignore=shutil.ignore_patterns("__pycache__")
    )
    # Present in the source tree, so its absence from the wheel means something.
    assert (src / "pamica" / "sample_data" / "amica15mac").exists()

    out = tmp_path_factory.mktemp("wheel_dist")
    build = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out), str(src)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    (path,) = out.glob("*.whl")
    return path


def test_wheel_ships_the_sample_without_the_binary(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert "pamica/validate.py" in names
    assert not [name for name in names if "amica15mac" in name]
    prefix = "pamica/sample_data/"
    shipped = {n.removeprefix(prefix) for n in names if n.startswith(prefix)}
    assert shipped == SAMPLE_FILES | {"__init__.py"}
    assert wheel.stat().st_size < MAX_WHEEL_BYTES


def test_harness_runs_from_the_wheel(wheel, tmp_path):
    """The harness end to end from the wheel's files alone: it fits the packaged
    sample, and with no reference binary to be found it says so and still
    reports the backend."""
    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = {
        "PYTHONPATH": str(site),
        # An override naming no file makes the resolver raise without a download.
        "PAMICA_NATIVE_BINARY": str(tmp_path / "no-such-binary"),
    }

    # An editable install answers for any pamica module the wheel lacks, so check
    # that every one the harness loads came from the wheel.
    code = (
        "import sys, pamica.validate\n"
        "for name, module in sys.modules.items():\n"
        "    if name.split('.')[0] == 'pamica': print(name, module.__file__)"
    )
    loaded = _run(["-c", code], cwd, **env)
    assert loaded.returncode == 0, loaded.stderr
    origin = dict(line.split(maxsplit=1) for line in loaded.stdout.splitlines())
    assert {"pamica.validate", "pamica.sample_data"} <= set(origin)
    outside = {n: p for n, p in origin.items() if not Path(p).is_relative_to(site)}
    assert outside == {}

    argv = ["-m", "pamica.validate", "--max-iter", "1", "--output-dir", "out"]
    result = _run(argv, cwd, **env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Loaded data: (32, 30504)" in result.stdout
    assert "installation has no amica15mac fallback" in result.stdout
    assert "Skipping Fortran comparison" in result.stdout
    assert (cwd / "out" / "validation_report.txt").exists()


def test_a_degenerate_numpy_run_raises_the_named_error(tmp_path):
    """A learning rate this large makes a real fit diverge."""
    data = validate.load_sample_data()[0][:, :4096]
    params = {"data_dim": 32, "num_mix": 3, "max_iter": 5, "lrate": 1e50}
    with pytest.raises(DegenerateFitError, match="ended degenerate") as caught:
        validate.run_numpy_amica(data, params, tmp_path, seed=42)
    assert caught.value.stop_reason is not None
    assert caught.value.stop_reason in str(caught.value)
