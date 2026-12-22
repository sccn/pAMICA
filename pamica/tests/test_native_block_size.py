"""The reference binary's per-thread ``block_size`` limit (issue #292).

The binary runs ``n_samples // (max_threads * block_size)`` blocks
(amica15.f90:1215-1227). With none it exits 0, reports LL 0 and writes NaN
weights, so ``AMICANative`` rejects such a ``block_size`` and
``validate_implementations.py`` clamps it and discards a run that ends that way.

The end-to-end tests run the real binary on the bundled sample EEG and skip
unless ``PAMICA_NATIVE_BINARY`` names one.
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from pamica import AMICANative
from pamica.numpy_impl.data import load_data_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from validate_implementations import (  # noqa: E402
    clamp_fortran_block_size,
    load_sample_data,
    reference_ll_failure,
    run_fortran_amica,
)

DATA = ROOT / "pamica" / "sample_data" / "eeglab_data.fdt"
N_SAMPLES = 2048

_BINARY = os.environ.get("PAMICA_NATIVE_BINARY")
requires_binary = pytest.mark.skipif(
    not _BINARY or not Path(_BINARY).exists(),
    reason="set PAMICA_NATIVE_BINARY to a built native binary for E2E tests",
)


@pytest.fixture(scope="module")
def short_data():
    """The first ``N_SAMPLES`` samples of the bundled recording."""
    data = load_data_file(str(DATA), 32, 30504, dtype=np.float32)
    return data[:, :N_SAMPLES].astype(np.float64)


# --------------------------------------------------------------------------
# AMICANative (no binary needed: the check precedes the binary's resolution)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "settings,block_size,max_threads",
    [
        ({"threads": 2}, 1025, 2),
        ({"max_threads": 4}, 513, 4),
        ({"max_threads": "4"}, "513", 4),  # as read from an input.param
        ({}, 205, 10),  # the default thread count
    ],
)
def test_fit_rejects_an_oversized_block_size(
    short_data, tmp_path, settings, block_size, max_threads
):
    """One sample above the limit raises, with every number needed to fix it.

    The binary path does not exist, so reaching the binary at all would raise
    ``FileNotFoundError`` instead."""
    eng = AMICANative(binary=tmp_path / "absent", block_size=block_size, **settings)
    with pytest.raises(ValueError) as exc:
        eng.fit(short_data)
    message = str(exc.value)
    assert f"block_size={block_size} " in message
    assert f"n_samples={N_SAMPLES} " in message
    assert f"max_threads={max_threads}:" in message
    assert f"block_size <= {N_SAMPLES // max_threads} " in message
    assert "per thread" in message


def test_fit_keyword_block_size_is_checked_too(short_data, tmp_path):
    eng = AMICANative(binary=tmp_path / "absent", threads=2)
    with pytest.raises(ValueError, match="block_size <= 1024 "):
        eng.fit(short_data, block_size=2048)


def test_fewer_samples_than_threads_asks_for_fewer_threads(short_data, tmp_path):
    """No ``block_size`` is valid here, the default included."""
    eng = AMICANative(binary=tmp_path / "absent", threads=4)
    with pytest.raises(ValueError, match="Use at most 3 threads"):
        eng.fit(short_data[:, :3])


@pytest.mark.parametrize("threads,block_size", [(1, 2048), (2, 1024), (10, 204)])
def test_block_size_at_the_limit_is_written_as_given(threads, block_size):
    eng = AMICANative(threads=threads, block_size=block_size)
    assert eng._input_params(32, N_SAMPLES, {})["block_size"] == block_size


@requires_binary
def test_binary_fits_at_the_limit(short_data):
    """The largest accepted value still leaves the binary a block."""
    eng = AMICANative(binary=_BINARY, threads=2, block_size=1024, max_iter=2)
    out = eng.fit(short_data).output_
    assert out is not None
    assert np.all(np.isfinite(out.W))
    assert out.LL[-1] < 0


# --------------------------------------------------------------------------
# validate_implementations.py
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "block_size,n_samples,max_threads,expected",
    [(4096, 2048, 1, 2048), (1025, 2048, 2, 1024)],
)
def test_harness_clamps_an_oversized_block_size(
    capsys, block_size, n_samples, max_threads, expected
):
    assert clamp_fortran_block_size(block_size, n_samples, max_threads) == expected
    out = capsys.readouterr().out
    assert f"block_size={block_size} exceeds" in out
    assert f"running it with block_size={expected} " in out


@pytest.mark.parametrize("block_size", [1, 8])
def test_harness_says_no_block_size_fits_fewer_samples_than_threads(capsys, block_size):
    assert clamp_fortran_block_size(block_size, n_samples=3, max_threads=10) == 1
    out = capsys.readouterr().out
    assert "no block_size leaves the reference run a block" in out
    assert "max_threads=10 threads on n_samples=3 samples" in out
    assert "exceeds" not in out


def test_harness_leaves_a_valid_block_size_alone(capsys):
    assert clamp_fortran_block_size(1024, 2048, 2) == 1024
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "final_ll,reason",
    [
        (0.0, "exactly 0"),
        (float("nan"), "nan"),
        (float("-inf"), "-inf"),
        (None, "no log-likelihood"),
    ],
)
def test_harness_calls_a_degenerate_ll_a_failure(final_ll, reason):
    failure = reference_ll_failure(final_ll)
    assert failure is not None and reason in failure


def test_harness_accepts_a_real_ll():
    assert reference_ll_failure(-3.41) is None


@pytest.mark.parametrize("field_dim", [N_SAMPLES, [N_SAMPLES], (N_SAMPLES,)])
def test_harness_clamps_for_every_field_dim_form(tmp_path, field_dim):
    """Checked on the written ``input.param``, so no AMICA binary is needed: the
    Python interpreter stands in as an executable that rejects the file."""
    data, params = load_sample_data()
    params.update(field_dim=field_dim, block_size=2 * N_SAMPLES)
    exe = Path(sys.executable)
    assert run_fortran_amica(data, params, tmp_path, seed=42, binary_path=exe) is None
    written = (tmp_path / "fortran_run" / "input.param").read_text().splitlines()
    assert f"field_dim {N_SAMPLES}" in written
    assert f"block_size {N_SAMPLES}" in written


def _run_harness_reference(tmp_path, **settings):
    """``run_fortran_amica`` on the first ``N_SAMPLES`` samples (the binary reads
    as many as ``field_dim`` says)."""
    assert _BINARY is not None
    data, params = load_sample_data()
    params.update(field_dim=[N_SAMPLES], max_iter=2, **settings)
    return run_fortran_amica(
        data[:, :N_SAMPLES], params, tmp_path, seed=42, binary_path=Path(_BINARY)
    )


@requires_binary
def test_harness_reference_run_survives_an_oversized_block_size(tmp_path, capsys):
    res = _run_harness_reference(tmp_path, block_size=2 * N_SAMPLES)
    assert "WARNING: block_size=4096 exceeds" in capsys.readouterr().out
    written = (tmp_path / "fortran_run" / "input.param").read_text()
    assert re.findall(r"^block_size (\d+)$", written, re.MULTILINE) == ["2048"]
    assert res is not None
    assert res["final_ll"] < 0
    assert np.all(np.isfinite(res["W"]))


@requires_binary
def test_harness_discards_a_zero_ll_reference_run(tmp_path, capsys):
    """The binary's own block-size search can still pick a block longer than the
    data; it exits 0 with LL 0, which must not be compared against."""
    res = _run_harness_reference(
        tmp_path, do_opt_block=1, blk_min=2 * N_SAMPLES, blk_max=2 * N_SAMPLES
    )
    assert "final LL is exactly 0" in capsys.readouterr().out
    assert res is None
