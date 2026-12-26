"""Tests for the native Fortran run engine (epic #165, phase 3).

Resolver logic is unit-tested directly; the engine is tested end-to-end against a
REAL native binary (no mocks) on the bundled sample EEG. The binary path comes
from ``PAMICA_NATIVE_BINARY`` (set in CI after building via native/build.sh, or
locally); the E2E tests skip cleanly when it is absent.
"""

import hashlib
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pamica import AMICANative, DegenerateFitError
from pamica.native import engine, resolver
from pamica.numpy_impl.data import load_data_file

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data"
DATA = SAMPLE / "eeglab_data.fdt"
_BINARY = os.environ.get("PAMICA_NATIVE_BINARY")


# --------------------------------------------------------------------------
# Resolver (no binary needed)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "system,machine,expected",
    [
        ("Darwin", "arm64", "macos-arm64"),
        ("Linux", "x86_64", "linux-x64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Windows", "AMD64", "windows-x64"),
        ("Windows", "ARM64", "windows-arm64"),
    ],
)
def test_platform_tag(monkeypatch, system, machine, expected):
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: machine)
    assert resolver.platform_tag() == expected


def test_platform_tag_unsupported_raises(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")  # Intel mac: not built
    with pytest.raises(RuntimeError, match="macos"):
        resolver.platform_tag()


def test_asset_name_alias_and_extension():
    # windows-arm64 has no native binary -> resolves to the x64 asset (#173).
    assert resolver.asset_name("windows-arm64") == "amica15-windows-x64.exe"
    assert resolver.asset_name("windows-x64") == "amica15-windows-x64.exe"
    assert resolver.asset_name("linux-arm64") == "amica15-linux-arm64"
    assert resolver.asset_name("macos-arm64") == "amica15-macos-arm64"


def test_verify_checksum(tmp_path):
    binary = tmp_path / "amica15-linux-x64"
    binary.write_bytes(b"not really a binary, but real bytes")
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    sha = tmp_path / "amica15-linux-x64.sha256"
    sha.write_text(f"{digest}  amica15-linux-x64\n")
    resolver.verify_checksum(binary, sha)  # passes

    binary.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolver.verify_checksum(binary, sha)


def test_resolve_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "amica"
    fake.write_bytes(b"x")
    monkeypatch.setenv("PAMICA_NATIVE_BINARY", str(fake))
    assert resolver.resolve() == fake
    monkeypatch.setenv("PAMICA_NATIVE_BINARY", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        resolver.resolve()


def test_resolve_no_download_without_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("PAMICA_NATIVE_BINARY", raising=False)
    monkeypatch.setenv("PAMICA_NATIVE_CACHE", str(tmp_path))
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    with pytest.raises(FileNotFoundError, match="download=False"):
        resolver.resolve(download=False)


def _fake_source(monkeypatch, tmp_path, *, content: bytes, good_sha: bool):
    """Redirect the resolver's downloader to a local 'release' directory, so the
    staging/verify/atomic-rename path is exercised with real files and no network."""
    src = tmp_path / "release"
    src.mkdir(exist_ok=True)
    (src / "amica15-linux-x64").write_bytes(content)
    digest = hashlib.sha256(content if good_sha else b"other").hexdigest()
    (src / "amica15-linux-x64.sha256").write_text(f"{digest}  amica15-linux-x64\n")

    def fake_download(url, dest):
        dest.write_bytes((src / Path(url).name).read_bytes())

    monkeypatch.setenv("PAMICA_NATIVE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("PAMICA_NATIVE_BINARY", raising=False)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr(resolver, "_download", fake_download)


def test_resolve_download_verifies_and_caches(monkeypatch, tmp_path):
    _fake_source(monkeypatch, tmp_path, content=b"binary-bytes", good_sha=True)
    path = resolver.resolve("v1")
    assert path.exists() and path.read_bytes() == b"binary-bytes"
    assert os.access(path, os.X_OK)  # marked executable only after verifying
    # second call hits the cache (same path, no re-download needed)
    assert resolver.resolve("v1") == path


def test_resolve_bad_checksum_does_not_poison_cache(monkeypatch, tmp_path):
    _fake_source(monkeypatch, tmp_path, content=b"tampered", good_sha=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolver.resolve("v1")
    # The unverified binary must NOT have landed at the cache path (else future
    # calls would return it unchecked -- the security bug this guards).
    cached = tmp_path / "cache" / "v1" / "amica15-linux-x64"
    assert not cached.exists()
    # A subsequent good download still succeeds (cache slot not poisoned).
    _fake_source(monkeypatch, tmp_path, content=b"good", good_sha=True)
    assert resolver.resolve("v1").read_bytes() == b"good"


# --------------------------------------------------------------------------
# Thread count written to input.param (no binary needed, issue #358)
# --------------------------------------------------------------------------
def _written_param(
    eng: AMICANative, n_samples: int = 30504, **fit_params: object
) -> dict[str, str]:
    """The key/value pairs ``eng.fit(X, **fit_params)`` writes to input.param
    for 32-channel data of ``n_samples``, parsed from the rendered text."""
    text = engine._render_param(eng._input_params(32, n_samples, fit_params))
    return dict(line.split(" ", 1) for line in text.splitlines())


def test_native_threads_sets_max_threads():
    """The binary takes its thread count from max_threads alone
    (omp_set_num_threads, amica15.f90:95-100), so ``threads`` must reach it."""
    assert _written_param(AMICANative())["max_threads"] == "10"
    written = _written_param(AMICANative(threads=2))
    assert written["max_threads"] == "2"
    # The default per-thread block follows the thread count, so the binary's
    # whole block stays pamica's 8192 samples.
    assert written["block_size"] == "4096"
    assert _written_param(AMICANative(max_threads=4))["max_threads"] == "4"


@pytest.mark.parametrize("max_threads", [4, "4", "04"])
def test_native_threads_accepts_equal_max_threads(max_threads):
    """benchmarks/reproduce_table1.py passes both, with equal values; a value
    copied from an input.param file arrives as text."""
    eng = AMICANative(threads=4, max_threads=max_threads)
    assert _written_param(eng)["max_threads"] == "4"
    fit_time = _written_param(AMICANative(threads=4), max_threads=max_threads)
    assert fit_time["max_threads"] == "4"


def test_native_threads_conflicting_max_threads_raises():
    with pytest.raises(ValueError, match="threads=2 .*max_threads=4"):
        AMICANative(threads=2, max_threads=4)
    # The same conflict can arrive through fit()'s keywords.
    with pytest.raises(ValueError, match="threads=2 .*max_threads=4"):
        AMICANative(threads=2).fit(np.zeros((4, 100)), max_threads=4)


@pytest.mark.parametrize("threads", [0, -1, 2.0, "2", True, "0", "-1", "2.5", "two"])
def test_native_threads_must_be_a_positive_integer(threads):
    with pytest.raises(ValueError, match="threads must be a positive integer"):
        AMICANative(threads=threads)


@pytest.mark.parametrize("threads", [3, np.int64(3)])
def test_native_threads_accepts_python_and_numpy_integers(threads):
    assert _written_param(AMICANative(threads=threads))["max_threads"] == "3"


@pytest.mark.parametrize(
    "max_threads", [0, -1, "0", "-1", "2.5", "two", 2.0, True, "\u0664"]
)
def test_native_max_threads_must_be_a_positive_integer(tmp_path, max_threads):
    """``max_threads=0`` divided by zero in the default block size, and a negative
    one passed the block-size check. The binary path does not exist, so a fit that
    got past the check would raise ``FileNotFoundError`` instead. Decimal text of a
    positive integer passes the check and is written as that integer."""
    eng = AMICANative(binary=tmp_path / "nope")
    with pytest.raises(ValueError, match="max_threads must be a positive integer"):
        eng.fit(np.zeros((4, 100)), max_threads=max_threads)
    with pytest.raises(ValueError, match="max_threads must be a positive integer"):
        eng.fit(np.zeros((4, 100)), max_threads=max_threads, block_size=8)
    for text in ("4", "04"):
        assert _written_param(AMICANative(), max_threads=text)["max_threads"] == "4"
        with pytest.raises(FileNotFoundError):
            eng.fit(np.zeros((4, 100)), max_threads=text)


def test_native_max_threads_text_sets_the_default_block():
    """A ``max_threads`` read from a file's text divides the default block the way
    the integer does."""
    written = _written_param(AMICANative(), max_threads="4")
    assert written["max_threads"] == "4"
    assert written["block_size"] == "2048"  # 8192 // 4


# --------------------------------------------------------------------------
# Engine end-to-end (real binary required)
# --------------------------------------------------------------------------
requires_binary = pytest.mark.skipif(
    not _BINARY or not Path(_BINARY).exists(),
    reason="set PAMICA_NATIVE_BINARY to a built native binary for E2E tests",
)


@pytest.fixture(scope="module")
def real_data():
    if not DATA.exists():
        pytest.skip("sample data missing")
    return load_data_file(str(DATA), 32, 30504, dtype=np.float32).astype(np.float64)


@requires_binary
def test_native_engine_runs_and_produces_amica_output(real_data):
    eng = AMICANative(binary=_BINARY, n_models=1, n_mix=3, max_iter=8, threads=2)
    eng.fit(real_data)
    out = eng.output_
    assert out is not None
    assert out.num_models == 1
    assert out.W.shape == (32, 32, 1)
    assert out.A.shape == (32, 32, 1)
    assert np.all(np.isfinite(out.W))
    # A working decomposition converges to a finite, negative per-sample LL.
    assert np.isfinite(out.LL[-1]) and out.LL[-1] < 0

    sources = eng.transform(real_data)
    assert sources.shape == (32, real_data.shape[1])
    assert np.all(np.isfinite(sources))


@requires_binary
def test_native_engine_threads_sets_the_binarys_thread_count(real_data, monkeypatch):
    """The binary itself reports the count ``threads`` asked for (issue #358).

    ``subprocess.run`` is wrapped, not replaced: the real binary runs and the
    wrapper keeps the input.param it read, its environment and its stdout,
    which the engine discards after a successful run.
    """
    runs = []
    real_run = subprocess.run

    def recording_run(*args, **kwargs):
        param_text = (kwargs["cwd"] / "input.param").read_text()
        proc = real_run(*args, **kwargs)
        runs.append((param_text, kwargs["env"], proc.stdout))
        return proc

    monkeypatch.setattr(engine.subprocess, "run", recording_run)
    AMICANative(binary=_BINARY, max_iter=2, threads=2).fit(real_data)

    ((param_text, env, stdout),) = runs
    assert "max_threads 2" in param_text.splitlines()
    assert env["OMP_NUM_THREADS"] == "2"
    using = re.search(r"using\s+(\d+)\s+threads", stdout)
    assert using is not None, stdout[:2000]
    assert int(using.group(1)) == 2


@requires_binary
def test_native_engine_asymmetric_sphere_reads_the_right_orientation(real_data):
    """``loadmodout`` must read the reference binary's own asymmetric sphere in
    the right orientation (issue #336), checked without any dependence on
    pamica's writer. ``do_approx_sphere=0`` is a plain kwarg: ``AMICANative``
    forwards any Fortran ``input.param`` field, and amica15.f90's param parser
    has a ``case('do_approx_sphere')`` branch (amica15.f90:3448-3455) over the
    exact sphering path (amica15.f90:495-508) -- not the default zero-phase
    component analysis (ZCA) sphering -- which produces a genuinely asymmetric
    sphere.

    The orientation check is that the loaded ``S`` whitens the covariance the
    reference itself computed: ``S @ cov @ S.T == I`` to float64 round-off,
    where ``cov`` is the population covariance of the mean-centered data
    (``Stmp/cnt`` via ``DSYRK`` then a scale by ``1/cnt``, amica15.f90:360-389 --
    matching ``torch.cov(..., correction=0)``, not NumPy/``torch.cov``'s default
    ``/(N-1)``). A transposed read would fail this (a general asymmetric
    whitening matrix does not satisfy it in the other orientation), which the
    second assertion below confirms is not a vacuous check.
    """
    eng = AMICANative(
        binary=_BINARY, n_models=1, n_mix=3, max_iter=8, threads=2, do_approx_sphere=0
    )
    eng.fit(real_data)
    out = eng.output_
    assert out is not None
    S = out.S[: out.num_pcs]
    assert S.shape == (32, 32), "expected a full-rank (no pcakeep) sphere"

    assert np.abs(S - S.T).max() > 1e-3, (
        "do_approx_sphere=0 sphere is unexpectedly symmetric; this test would "
        "not guard anything"
    )

    mean = real_data.mean(axis=1, keepdims=True)
    Xc = real_data - mean
    cov = (Xc @ Xc.T) / Xc.shape[1]
    identity = np.eye(out.num_pcs)

    whitened = S @ cov @ S.T
    max_err = np.abs(whitened - identity).max()
    assert max_err < 1e-8, f"S @ cov @ S.T is not the identity: max err {max_err:.3e}"

    whitened_transposed = S.T @ cov @ S
    max_err_t = np.abs(whitened_transposed - identity).max()
    assert max_err_t > 1.0, (
        f"S.T @ cov @ S is unexpectedly close to the identity ({max_err_t:.3e}); "
        "this check would not catch a transposed read"
    )


@requires_binary
def test_native_engine_param_aliases_and_multimodel(real_data):
    # n_models/n_mix aliases reach the Fortran num_models/num_mix_comps. Full data
    # + enough iterations for a finite 2-model fit (a slice too short for its
    # block ends with NaN weights -- exercised separately below).
    eng = AMICANative(binary=_BINARY, n_models=2, n_mix=3, max_iter=15, threads=2)
    eng.fit(real_data)
    assert eng.output_ is not None
    assert eng.output_.num_models == 2
    assert eng.output_.W.shape == (32, 32, 2)
    assert np.all(np.isfinite(eng.output_.W))


@requires_binary
def test_native_engine_degenerate_fit_raises_clearly(real_data):
    # A run that ends with non-finite weights must be reported as a degenerate
    # fit, not let loadmodout's pinv raise an opaque SVD error (cf. the #50
    # degenerate-fit contract). fit() rejects a block_size that leaves the binary
    # no block (issue #292), so this run gets there through the binary's own
    # block-size search: its one candidate, 2048 samples for each of two threads,
    # leaves 2048 // (2 * 2048) = 0 blocks and NaN weights.
    eng = AMICANative(
        binary=_BINARY,
        n_models=2,
        max_iter=3,
        threads=2,
        do_opt_block=1,
        blk_min=2048,
        blk_max=2048,
    )
    with pytest.raises(DegenerateFitError, match="non-finite weights") as caught:
        eng.fit(real_data[:, :2048])
    assert caught.value.stop_reason == "nan_params"


@requires_binary
def test_native_engine_truncated_output_is_not_a_degenerate_fit(real_data, tmp_path):
    """The real binary runs a real fit; the script around it then empties ``W``,
    as a full disk would."""
    assert _BINARY is not None
    binary = Path(_BINARY).resolve()
    script = tmp_path / "truncating"
    script.write_text(f'#!/bin/sh\n"{binary}" "$@" || exit $?\n: > amicaout/W\n')
    script.chmod(0o755)
    eng = AMICANative(binary=script, max_iter=2, threads=1)
    with pytest.raises(RuntimeError, match="empty 'W' file") as caught:
        eng.fit(real_data[:, :2048])
    assert type(caught.value) is RuntimeError


@requires_binary
def test_native_engine_rejects_non_2d(real_data):
    with pytest.raises(ValueError, match="2-D"):
        AMICANative(binary=_BINARY).fit(real_data[0])


def test_native_engine_missing_binary_errors(tmp_path):
    eng = AMICANative(binary=tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        eng.fit(np.zeros((4, 100)))
