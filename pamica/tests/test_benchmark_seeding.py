"""Every side of the benchmark protocols starts from an explicit seed, and both
sides of the multi-model ensemble use the same ``invsigmin`` (issue #360).

``benchmarks/reproduce_table1.py`` used to leave the reference's seed to the
clock, and ``benchmarks/benchmark_dimsweep.py`` left NumPy's and the native
binary's. The call sites are read from the source, the settings are the ones
the scripts write for the binary, and the fits run on the bundled sample EEG.
"""

import ast
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pamica import AMICANative
from pamica.numpy_impl.data import load_data_file

_REPO = Path(__file__).resolve().parents[2]
_FDT = _REPO / "pamica" / "sample_data" / "eeglab_data.fdt"
_BINARY = os.environ.get("PAMICA_NATIVE_BINARY")

# Constructors that take the run's seed; the AMICA wrapper takes it in fit().
_SEEDED_CONSTRUCTORS = {"AMICANative", "AMICA_NumPy", "AMICATorchNG", "AMICAMLXNG"}


def _load_script(name: str):
    path = _REPO / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


table1 = _load_script("reproduce_table1")
dimsweep = _load_script("benchmark_dimsweep")


@pytest.fixture(scope="module")
def sample_eeg() -> np.ndarray:
    return load_data_file(str(_FDT), 32, 30504, dtype=np.float32).astype(np.float64)


def _calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _has_seed(call: ast.Call) -> bool:
    """The call passes ``seed=`` by name, with something other than ``None``."""
    return any(
        kw.arg == "seed"
        and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
        for kw in call.keywords
    )


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            "reproduce_table1",
            {"AMICANative": 2, "AMICA_NumPy": 1, "AMICATorchNG": 1, "AMICA": 2},
        ),
        ("benchmark_dimsweep", {"AMICA_NumPy": 1, "AMICATorchNG": 1, "AMICAMLXNG": 1}),
    ],
)
def test_every_fit_call_site_passes_a_seed(script, expected):
    """``expected`` counts the call sites found, so a renamed import cannot
    leave the check with nothing to look at."""
    tree = ast.parse((_REPO / "benchmarks" / f"{script}.py").read_text("utf-8"))
    found: dict[str, int] = {}
    unseeded: list[str] = []
    for func in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        calls = _calls(func)
        for call in calls:
            if not isinstance(call.func, ast.Name):
                continue
            name = call.func.id
            if name in _SEEDED_CONSTRUCTORS:
                seeded = _has_seed(call)
            elif name == "AMICA":
                fits = [
                    c
                    for c in calls
                    if isinstance(c.func, ast.Attribute)
                    and c.func.attr == "fit"
                    and isinstance(c.func.value, ast.Name)
                    and c.func.value.id == "model"
                ]
                seeded = bool(fits) and all(_has_seed(c) for c in fits)
            else:
                continue
            found[name] = found.get(name, 0) + 1
            if not seeded:
                unseeded.append(f"{func.name}:{call.lineno} {name}")
    assert not unseeded
    assert found == expected


def _ensemble_pamica_fit_keywords() -> dict[str, ast.expr]:
    tree = ast.parse(Path(table1.__file__).read_text("utf-8"))
    (func,) = (
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_multimodel_ensemble"
    )
    (fit,) = (
        c
        for c in _calls(func)
        if isinstance(c.func, ast.Attribute)
        and c.func.attr == "fit"
        and isinstance(c.func.value, ast.Name)
        and c.func.value.id == "model"
    )
    return {kw.arg: kw.value for kw in fit.keywords if kw.arg is not None}


def test_ensemble_invsigmin_matches_in_the_written_param_file():
    """The value is compared as the text the binary parses: ``%f`` would turn
    1e-8 into 0.000000."""
    from pamica.native.engine import _render_param

    eng = AMICANative(threads=2, seed=1, **table1.multimodel_reference_kwargs(3))
    text = _render_param(eng._input_params(32, 30504, {}))
    written = dict(line.split(" ", 1) for line in text.splitlines())
    pamica_value = _ensemble_pamica_fit_keywords()["invsigmin"]
    assert isinstance(pamica_value, ast.Name)
    assert float(written["invsigmin"]) == getattr(table1, pamica_value.id) == 1e-8
    assert written["seed"] == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="needs a /bin/sh executable")
def test_single_model_sweep_writes_each_seed_for_the_binary(sample_eeg, tmp_path):
    """The sweep's reference runs get the sweep's own seeds. The executable
    copies each ``input.param`` and exits nonzero, so every run is skipped as a
    failed one and no result is made up."""
    recorder = tmp_path / "record_param"
    recorder.write_text(
        f'#!/bin/sh\ncat input.param >> "{tmp_path / "params.txt"}"\nexit 1\n'
    )
    recorder.chmod(0o755)
    out = table1.run_single_model_sweep(
        sample_eeg, [301, 302, 303], 5, 1, torch.device("cpu"), recorder, "test"
    )
    assert out["n_fortran_ok"] == 0
    lines = (tmp_path / "params.txt").read_text().splitlines()
    assert [ln for ln in lines if ln.startswith("seed ")] == [
        "seed 301",
        "seed 302",
        "seed 303",
    ]


def test_dimsweep_numpy_starts_where_torch_does(sample_eeg):
    """NumPy's log-likelihood column repeats, and matches PyTorch's far below
    the 4.2e-3 that the unseeded column was off by."""
    data = sample_eeg[:8, :4096]
    _, first = dimsweep._run_numpy(data, iters=5, repeats=1)
    _, second = dimsweep._run_numpy(data, iters=5, repeats=1)
    _, torch_ll = dimsweep._run_torch(data, "cpu", "f64", iters=5, repeats=1)
    assert first == pytest.approx(second, abs=1e-12)
    assert first == pytest.approx(torch_ll, abs=1e-7)


def test_dimsweep_native_param_carries_the_seed(tmp_path):
    dimsweep._write_fortran_param(
        tmp_path, nc=16, ns=5000, iters=5, threads=1, n_models=1
    )
    lines = (tmp_path / "input.param").read_text().splitlines()
    assert [ln for ln in lines if ln.split()[:1] == ["seed"]] == [
        f"seed {dimsweep.SEED}"
    ]


requires_binary = pytest.mark.skipif(
    not _BINARY or not Path(_BINARY).exists(),
    reason="set PAMICA_NATIVE_BINARY to a built native binary for E2E tests",
)


@requires_binary
def test_single_model_sweep_repeats(sample_eeg):
    """A rerun gives the same numbers up to round-off, on one reference thread,
    and the seeds within a sweep still give different starts."""
    first, second = (
        table1.run_single_model_sweep(
            sample_eeg, [301, 302], 3, 1, torch.device("cpu"), Path(str(_BINARY)), "t"
        )
        for _ in range(2)
    )
    assert first["n_seeds_ok"] == 2
    assert first == pytest.approx(second, rel=1e-9, abs=1e-9)
    assert first["fortran_ll_sd"] > 1e-6


@requires_binary
def test_multimodel_ensemble_repeats(sample_eeg):
    first, second = (
        table1.run_multimodel_ensemble(
            sample_eeg, 2, 3, 1, torch.device("cpu"), Path(str(_BINARY))
        )[1]
        for _ in range(2)
    )
    for key in ("Fs", "Gs", "F_ll", "G_ll"):
        assert len(first[key]) == 2
        np.testing.assert_allclose(first[key], second[key], rtol=1e-9, atol=1e-9)
    assert abs(first["F_ll"][0] - first["F_ll"][1]) > 1e-6
