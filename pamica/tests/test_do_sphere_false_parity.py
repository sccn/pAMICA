"""``do_sphere=False`` follows the reference's no-sphere branch on every array
backend (issue #328).

The reference divides each channel by its standard deviation and adds
``sum(0.5*log(S(i,i)))`` to the likelihood (amica15.f90:516-526); pamica fitted
the unscaled data with an identity sphere. The rule is one shared function,
``pamica.channel_scaling.variance_normalization``. This module checks it against
a literal transcription of the Fortran loop, and checks that PyTorch, NumPy and
MLX all apply it, in the sphere, the likelihood and the fitted trajectory.

There is no native-binary oracle here. The reference binary cannot run
``do_sphere 0``: amica15.f90:568 copies the sphere into ``Stmp2``, which only
the sphering branch allocates (:470), and the v0.3.3 macOS build hangs there.
``docs/guides/amica-differences.md`` records this.

PyTorch and NumPy always run, so a divergence between them cannot land. MLX is
an optional Apple-Silicon backend, and its checks skip one by one. The data are
the bundled sample electroencephalography (EEG) recording (32 channels x 30504
frames), with one channel zeroed for the flat-channel tests and one sample set
to NaN for the degenerate-fit test.

Measured on an Apple M4 Pro over 8 iterations, one and two models, mean removal
on and off (largest deviation from PyTorch):

=======  =======  =================  ==================  ==============
backend  sphere   LL, iteration 1    ``A``, iteration 1  LL, 8 its
=======  =======  =================  ==================  ==============
NumPy    7.8e-16  1.8e-15            7.5e-16             6.3e-8
MLX      0        2.5e-7             1.4e-7              5.1e-5
=======  =======  =================  ==================  ==============

The later growth is the optimizer amplifying round-off, as it does with
sphering on.
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Tuple

import numpy as np
import pytest
import torch

from pamica import AMICA_NumPy
from pamica.channel_scaling import variance_normalization
from pamica.numpy_impl.data import preprocess_data
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
NMIX = 3
SEED = 42
ITERATIONS = 5
FLAT_CHANNEL = 5

BACKENDS = ["torch", "numpy", "mlx"]

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


class Fit(NamedTuple):
    """What these tests compare, in float64."""

    sphere: np.ndarray
    sldet: float
    n_sources: int
    ll: np.ndarray
    A: np.ndarray
    sensor_maps: np.ndarray


def _mlx_core():
    """The MLX backend module, or skip this test (never the whole module)."""
    mlx_core = pytest.importorskip(
        "pamica.mlx_impl.core", reason="MLX not installed (Apple Silicon only)"
    )
    mx = mlx_core.mx
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")
    return mlx_core


def _model(backend: str, max_iter: int, **kwargs) -> Any:
    kwargs = {"seed": SEED, "n_mix": NMIX, "do_sphere": False, "lrate": 0.05, **kwargs}
    if backend == "torch":
        return AMICATorchNG(n_channels=NW, device="cpu", dtype=torch.float64, **kwargs)
    if backend == "mlx":
        return _mlx_core().AMICAMLXNG(n_channels=NW, **kwargs)
    kwargs["num_mix"] = kwargs.pop("n_mix")
    kwargs["num_models"] = kwargs.pop("n_models", 1)
    return AMICA_NumPy(max_iter=max_iter, use_tqdm=False, **kwargs)


def _fit(backend: str, X: np.ndarray, max_iter: int = ITERATIONS, **kwargs) -> Fit:
    m = _model(backend, max_iter, **kwargs)
    if backend == "numpy":
        m.fit(X)
        assert m.converged is True
        sphere, ll, n = m.sphere, m.ll, m.data_dim
    else:
        m.fit(X, max_iter=max_iter, verbose=False)
        assert m.stop_reason not in m._DEGENERATE_STOP_REASONS
        # MLX keeps the float64 sphere it computed beside the float32 one.
        sphere = m.sphere.numpy() if backend == "torch" else m._sphere_np
        ll, n = m.ll_history, m.n_channels
    return Fit(
        sphere=np.asarray(sphere),
        sldet=m.sldet,
        n_sources=n,
        ll=np.asarray(ll, dtype=np.float64),
        A=np.asarray(m.A, dtype=np.float64),
        sensor_maps=np.asarray(m.get_sensor_mixing_matrix()),
    )


def _reference_branch(data: np.ndarray) -> Tuple[np.ndarray, float]:
    """amica15.f90:371-386 and 516-526, line by line: the covariance of the data
    as they are after the (optional) mean removal, then the no-sphere loop."""
    nx, cnt = data.shape
    Stmp = (data @ data.T) / cnt
    S = np.zeros((nx, nx))
    sldet = 0.0
    for i in range(nx):
        if Stmp[i, i] > 0.0:
            S[i, i] = 1.0 / np.sqrt(Stmp[i, i])
            sldet = sldet + 0.5 * np.log(S[i, i])
    return S, float(sldet)


def _demean(X: np.ndarray, do_mean: bool) -> np.ndarray:
    return X - X.mean(axis=1, keepdims=True) if do_mean else X


@pytest.fixture(scope="module")
def real_data() -> np.ndarray:
    return load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD).astype(
        np.float64
    )


@pytest.fixture(scope="module")
def flat_data(real_data) -> np.ndarray:
    """The recording with one dead channel (all zeros)."""
    X = real_data.copy()
    X[FLAT_CHANNEL] = 0.0
    return X


@pytest.fixture(scope="module")
def fits(real_data) -> Callable[..., Fit]:
    """Fit each (backend, do_mean, n_models) once per module and share it."""
    cache: Dict[Tuple[str, bool, int], Fit] = {}

    def get(backend: str, do_mean: bool = True, n_models: int = 1) -> Fit:
        if backend == "mlx":
            _mlx_core()  # skip before fitting, not after
        key = (backend, do_mean, n_models)
        if key not in cache:
            cache[key] = _fit(backend, real_data, do_mean=do_mean, n_models=n_models)
        return cache[key]

    return get


# --- the shared rule against the Fortran source ------------------------------
@pytest.mark.parametrize("do_mean", [True, False])
def test_rule_matches_the_fortran_loop(real_data, do_mean):
    data = _demean(real_data, do_mean)
    S, sldet = variance_normalization(data)
    S_ref, sldet_ref = _reference_branch(data)
    assert S.shape == (NW, NW)  # numeigs = nx
    np.testing.assert_allclose(S, S_ref, rtol=1e-12, atol=0)
    assert sldet == pytest.approx(sldet_ref, rel=1e-12)


def test_without_mean_removal_the_second_moment_is_uncentered(real_data):
    """The reference's covariance is X X^T / N of whatever the mean step left
    (amica15.f90:371-386), so do_mean=False scales by the root mean square. The
    channel means of this recording are large enough to tell the two apart."""
    S, _ = variance_normalization(real_data)
    rms = np.sqrt((real_data**2).mean(axis=1))
    np.testing.assert_allclose(np.diag(S), 1.0 / rms, rtol=1e-12)
    assert np.max(np.abs(np.diag(S) * real_data.std(axis=1) - 1.0)) > 0.1


def test_sldet_is_the_references_half_log_determinant(real_data):
    """0.5*log(S(i,i)) sums to half of log|det S| (amica15.f90:524)."""
    S, sldet = variance_normalization(_demean(real_data, True))
    assert sldet == pytest.approx(0.5 * np.log(np.diag(S)).sum(), rel=1e-12)


def test_flat_channel_gets_a_zero_row_and_a_warning(flat_data, real_data, caplog):
    data = _demean(flat_data, True)
    with caplog.at_level(logging.WARNING, logger="pamica.channel_scaling"):
        S, sldet = variance_normalization(data)
        assert [f"channel(s) [{FLAT_CHANNEL}]" in m for m in caplog.messages] == [True]
        S_ref, sldet_ref = _reference_branch(data)
        np.testing.assert_allclose(S, S_ref, rtol=1e-12, atol=0)
        assert not S[FLAT_CHANNEL].any()
        assert sldet == pytest.approx(sldet_ref, rel=1e-12)
        caplog.clear()
        variance_normalization(_demean(real_data, True))
    assert caplog.messages == []


def test_preprocess_data_applies_the_rule(real_data):
    data, mean, sphere = preprocess_data(real_data, do_mean=True, do_sphere=False)
    S, _ = variance_normalization(real_data - mean)
    np.testing.assert_array_equal(sphere, S)
    np.testing.assert_allclose(data.std(axis=1), 1.0, rtol=1e-12)


# --- every backend applies it ------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("do_mean", [True, False])
def test_backend_uses_the_reference_sphere(fits, real_data, backend, do_mean):
    fit = fits(backend, do_mean)
    S_ref, sldet_ref = _reference_branch(_demean(real_data, do_mean))
    assert fit.n_sources == NW
    np.testing.assert_allclose(fit.sphere, S_ref, rtol=1e-11, atol=0)
    assert fit.sldet == pytest.approx(sldet_ref, rel=1e-11)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fit_sees_the_scaled_data_and_reports_sldet(fits, real_data, backend):
    """Fitting data that were normalized beforehand is the same fit: its own
    sphere is the identity and its sldet zero, so the trajectories differ only by
    the constant sldet / nw that the likelihood carries."""
    fit = fits(backend)
    S, sldet = variance_normalization(_demean(real_data, True))
    scaled = _fit(backend, S @ _demean(real_data, True))
    atol = 1e-3 if backend == "mlx" else 1e-7
    np.testing.assert_allclose(scaled.sphere, np.eye(NW), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fit.ll - scaled.ll, sldet / NW, rtol=0, atol=atol)


@pytest.mark.parametrize("n_models", [1, 2])
@pytest.mark.parametrize("do_mean", [True, False])
def test_torch_and_numpy_follow_the_same_trajectory(fits, do_mean, n_models):
    """Unconditional anti-drift pair: round-off on the first iteration, and close
    while round-off grows afterwards."""
    t = fits("torch", do_mean, n_models)
    n = fits("numpy", do_mean, n_models)
    np.testing.assert_allclose(n.sphere, t.sphere, rtol=1e-12, atol=0)
    assert n.sldet == pytest.approx(t.sldet, rel=1e-12)
    assert len(t.ll) == len(n.ll) == ITERATIONS
    assert abs(n.ll[0] - t.ll[0]) < 1e-12
    np.testing.assert_allclose(n.ll, t.ll, rtol=0, atol=1e-7)
    np.testing.assert_allclose(n.A, t.A, rtol=0, atol=1e-5)


@pytest.mark.parametrize("do_mean", [True, False])
def test_torch_and_numpy_first_update_matches_to_round_off(real_data, do_mean):
    t = _fit("torch", real_data, max_iter=1, do_mean=do_mean)
    n = _fit("numpy", real_data, max_iter=1, do_mean=do_mean)
    np.testing.assert_allclose(n.A, t.A, rtol=0, atol=1e-13)


@pytest.mark.parametrize("n_models", [1, 2])
@pytest.mark.parametrize("do_mean", [True, False])
def test_mlx_follows_the_torch_trajectory(fits, do_mean, n_models):
    """The sphere is computed in float64 on the host; the fit is float32."""
    m = fits("mlx", do_mean, n_models)
    t = fits("torch", do_mean, n_models)
    np.testing.assert_allclose(m.sphere, t.sphere, rtol=1e-12, atol=0)
    assert m.sldet == pytest.approx(t.sldet, rel=1e-12)
    assert abs(m.ll[0] - t.ll[0]) < 1e-5
    np.testing.assert_allclose(m.ll, t.ll, rtol=0, atol=1e-3)


# --- edge cases on every backend ---------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_flat_channel_fits_at_full_width(flat_data, backend):
    """The reference keeps every dimension (numeigs = nx) and gives the flat
    channel a zero row. The fit stays finite, and no component maps to it."""
    fit = _fit(backend, flat_data)
    S_ref, sldet_ref = _reference_branch(_demean(flat_data, True))
    assert fit.n_sources == NW
    np.testing.assert_allclose(fit.sphere, S_ref, rtol=1e-11, atol=0)
    assert fit.sldet == pytest.approx(sldet_ref, rel=1e-11)
    assert np.isfinite(fit.ll).all() and np.isfinite(fit.A).all()
    np.testing.assert_allclose(fit.sensor_maps[FLAT_CHANNEL], 0.0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_nan_data_still_ends_as_a_degenerate_fit(real_data, backend):
    """A NaN variance gives a zero row, which must not hide the NaN samples.
    ``restartiter=0`` turns off the NumPy backend's restarts after a non-finite
    likelihood, so it stops on the first one as the other two do."""
    X = real_data[:, :4096].copy()
    X[0, 0] = np.nan
    if backend == "numpy":
        m = _model(backend, 3, do_mean=False, restartiter=0)
        m.fit(X)
        assert m.converged is False
        assert "Non-finite" in m.stop_reason
    else:
        m = _model(backend, 3, do_mean=False)
        m.fit(X, max_iter=3, verbose=False)
        assert m.stop_reason == "nan_ll"
