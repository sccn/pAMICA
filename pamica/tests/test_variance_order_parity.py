"""``variance_order`` on the NumPy backend, checked against PyTorch and MLX (issue #317).

``AMICA_NumPy`` now exposes the EEGLAB back-projected-variance component order
that ``AMICATorchNG`` and ``AMICAMLXNG`` already expose. Each backend writes the
ordering arithmetic itself, so these tests pin that the copies agree on the same
fitted state. Every comparison starts from ONE real fitted model, copied into the
other backend, so only the ordering arithmetic differs and not the fitting
trajectory (the construction of ``test_mlx_transform_cross_backend.py``).

The NumPy order is also checked against the EEGLAB ordering that ``loadmodout``
applies on read. The refusals are covered as well: an unfitted or degenerate model
raises, and a ``model_idx`` that is out of range or not an int is rejected by name.

Real bundled sample EEG only, no synthetic data or mocks (``.rules/testing.md``).
The MLX leg self-skips unless MLX and an Apple GPU are present; the NumPy and
PyTorch legs always run.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pamica.numpy_impl.core import AMICA as AMICA_NumPy
from pamica.numpy_impl.load import loadmodout
from pamica.torch_impl import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
NMIX = 3
SEED = 42
BLOCK = 256
# The ordering is a function of the fitted state, so a short real fit exercises
# it; the parity claims do not depend on convergence.
N_SAMPLES = 4096
MAX_ITER = 10
# Identical arithmetic on identical float64 inputs, so agreement is at round-off.
RTOL = 1e-12

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def real_data() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return data[:, :N_SAMPLES].astype(np.float64)


def _as_f64(value) -> np.ndarray:
    return np.array(value, dtype=np.float64)


def _held(value):
    """A twin attribute this module set itself; the assert narrows its Optional type."""
    assert value is not None
    return value


def _fit_numpy(
    data: np.ndarray, n_models: int, outdir: Path, max_iter: int = MAX_ITER
) -> AMICA_NumPy:
    model = AMICA_NumPy(
        num_models=n_models,
        num_mix=NMIX,
        max_iter=max_iter,
        seed=SEED,
        block_size=BLOCK,
        do_newton=False,
        use_tqdm=False,
        outdir=str(outdir),
    )
    model.fit(data)
    assert model.converged
    return model


@pytest.fixture(scope="module", params=[1, 2], ids=["one-model", "two-models"])
def numpy_fit(request, real_data, tmp_path_factory) -> AMICA_NumPy:
    """A real NumPy fit with one and with two models, shared read-only."""
    return _fit_numpy(real_data, request.param, tmp_path_factory.mktemp("numpy_fit"))


@pytest.fixture
def small_fit(real_data, tmp_path) -> AMICA_NumPy:
    """A fresh, cheap fit for the tests that mutate the model's state."""
    return _fit_numpy(real_data[:, :1024], 1, tmp_path / "small", max_iter=2)


def _torch_twin_of_numpy(model: AMICA_NumPy) -> AMICATorchNG:
    """A float64 ``AMICATorchNG`` holding the fitted NumPy model's exact state.

    Every fitted array is copied as is, ``W`` included, so the two models differ
    only in the ordering arithmetic each one runs.
    """
    ng = AMICATorchNG(
        n_channels=NW,
        n_models=model.num_models,
        n_mix=NMIX,
        device="cpu",
        dtype=torch.float64,
        seed=SEED,
    )
    for name in ("A", "W", "c", "mu", "alpha", "beta", "rho", "gm", "mean", "sphere"):
        setattr(ng, name, torch.from_numpy(_as_f64(getattr(model, name))))
    ng.comp_list = torch.from_numpy(np.array(model.comp_list, dtype=np.int64))
    return ng


def _numpy_twin_of_mlx(mlx_model, outdir: Path) -> AMICA_NumPy:
    """A NumPy model holding the fitted MLX model's exact state.

    MLX keeps ``W`` model-major, ``(n_models, n, n)``, where NumPy keeps
    ``(n, n, n_models)``. The float32 values are widened to float64, which is how
    MLX's own ordering reads them, so both sides compute from identical inputs.
    """
    twin = AMICA_NumPy(
        num_models=mlx_model.n_models,
        num_mix=NMIX,
        outdir=str(outdir),
        use_tqdm=False,
    )
    twin.data_dim = NW
    twin.converged = True
    twin.A = _as_f64(mlx_model.A)
    twin.W = np.transpose(_as_f64(mlx_model.W), (1, 2, 0))
    twin.c = _as_f64(mlx_model.c)
    twin.mu = _as_f64(mlx_model.mu)
    twin.alpha = _as_f64(mlx_model.alpha)
    twin.beta = _as_f64(mlx_model.beta)
    twin.rho = _as_f64(mlx_model.rho)
    twin.gm = _as_f64(mlx_model.gm)
    twin.mean = _as_f64(mlx_model.mean)
    twin.sphere = _as_f64(mlx_model.sphere)
    twin.comp_list = np.array(mlx_model.comp_list, dtype=np.int64)
    return twin


def _mlx_backend():
    """The MLX backend class, or skip this test (never the whole module)."""
    mx = pytest.importorskip(
        "mlx.core", reason="MLX not installed (Apple Silicon only)"
    )
    mlx_impl = pytest.importorskip(
        "pamica.mlx_impl.core", reason="MLX not installed (Apple Silicon only)"
    )
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("MLX has no Apple GPU device")
    return mlx_impl.AMICAMLXNG


def _assert_ranked(order: np.ndarray, svar: np.ndarray) -> None:
    """``order`` permutes the sources, ranked by descending variance."""
    assert order.dtype.kind == "i"
    assert sorted(order.tolist()) == list(range(NW))
    assert np.all(np.diff(svar) <= 0)
    assert svar[0] > svar[-1], "all variances equal: the ordering is vacuous"


def _assert_same_ordering(order, svar, other_order, other_svar, label: str) -> None:
    np.testing.assert_array_equal(order, other_order, err_msg=f"{label}: order")
    np.testing.assert_allclose(
        svar, other_svar, rtol=RTOL, atol=0.0, err_msg=f"{label}: svar"
    )


def test_variance_order_numpy_matches_torch_twin(numpy_fit):
    """NumPy and PyTorch order the same fitted state identically, for every model."""
    twin = _torch_twin_of_numpy(numpy_fit)
    # The twin holds the same arrays, so any disagreement is in the arithmetic.
    np.testing.assert_array_equal(_held(twin.W).numpy(), numpy_fit.W)
    np.testing.assert_array_equal(_held(twin.comp_list).numpy(), numpy_fit.comp_list)
    np.testing.assert_array_equal(_held(twin.sphere).numpy(), numpy_fit.sphere)
    for h in range(numpy_fit.num_models):
        order, svar = numpy_fit.variance_order(h, return_svar=True)
        t_order, t_svar = twin.variance_order(h, return_svar=True)
        _assert_same_ordering(order, svar, t_order, t_svar, f"torch model_idx={h}")
        _assert_ranked(order, svar)


@pytest.mark.parametrize("n_models", [1, 2])
def test_variance_order_numpy_matches_mlx_fit(real_data, tmp_path, n_models):
    """NumPy orders an MLX fit's state identically (float32 state, float64 maths)."""
    AMICAMLXNG = _mlx_backend()
    mlx_model = AMICAMLXNG(
        n_channels=NW, n_models=n_models, n_mix=NMIX, seed=SEED, block_size=BLOCK
    )
    mlx_model.fit(real_data.astype(np.float32), max_iter=MAX_ITER, verbose=False)
    assert mlx_model.stop_reason not in AMICAMLXNG._DEGENERATE_STOP_REASONS
    twin = _numpy_twin_of_mlx(mlx_model, tmp_path / "twin")
    # The transposed MLX W must still be the unmixing of its own mixing block.
    for h in range(n_models):
        A, comp_list, W = _held(twin.A), _held(twin.comp_list), _held(twin.W)
        np.testing.assert_allclose(
            W[:, :, h], np.linalg.inv(A[comp_list[:, h], :]), rtol=1e-3, atol=1e-4
        )
    for h in range(n_models):
        order, svar = twin.variance_order(h, return_svar=True)
        m_order, m_svar = mlx_model.variance_order(h, return_svar=True)
        _assert_same_ordering(order, svar, m_order, m_svar, f"mlx model_idx={h}")
        _assert_ranked(order, svar)


def test_variance_order_numpy_matches_loadmodout(numpy_fit):
    """The NumPy order is EEGLAB's: the loader applies the same ordering on read.

    ``loadmodout`` (the Python port of EEGLAB's ``loadmodout15``) sorts each
    model's components by back-projected variance and sorts the models by gm, so
    loaded model ``h`` is fit model ``gm_ord[h]``.
    """
    mod = loadmodout(_held(numpy_fit.outdir))
    gm_ord = np.argsort(_held(numpy_fit.gm))[::-1]
    assert mod.num_models == numpy_fit.num_models
    for h_loaded, h_fit in enumerate(gm_ord):
        order = numpy_fit.variance_order(int(h_fit))
        np.testing.assert_array_equal(
            order, mod.origord[:, h_loaded], err_msg=f"loaded model {h_loaded}"
        )


def test_variance_order_numpy_return_contract(numpy_fit):
    """The default call returns the order alone; ``return_svar`` adds the variances."""
    order = numpy_fit.variance_order()
    assert isinstance(order, np.ndarray)
    order_with_svar, svar = numpy_fit.variance_order(return_svar=True)
    np.testing.assert_array_equal(order, order_with_svar)
    _assert_ranked(order, svar)


def test_variance_order_numpy_is_non_mutating(numpy_fit):
    """Ordering reports the display order and leaves the fitted parameters alone."""
    names = ("A", "W", "comp_list", "alpha", "mu", "beta", "rho", "c", "gm")
    before = {name: _as_f64(getattr(numpy_fit, name)) for name in names}
    for h in range(numpy_fit.num_models):
        numpy_fit.variance_order(h, return_svar=True)
    for name in names:
        np.testing.assert_array_equal(
            _as_f64(getattr(numpy_fit, name)), before[name], err_msg=name
        )


def test_variance_order_numpy_refuses_unfitted(tmp_path):
    model = AMICA_NumPy(
        num_models=1, num_mix=NMIX, outdir=str(tmp_path / "unfit"), use_tqdm=False
    )
    with pytest.raises(RuntimeError, match="fitted"):
        model.variance_order()


def test_variance_order_numpy_refuses_degenerate_fit(small_fit):
    small_fit.converged = False
    small_fit.stop_reason = "Non-finite likelihood (NaN/-inf) encountered"
    with pytest.raises(RuntimeError, match="degenerate"):
        small_fit.variance_order()


def test_variance_order_numpy_refuses_nonfinite_parameter(small_fit):
    """Defense in depth: a non-degenerate state with one NaN mixing entry is refused."""
    small_fit.converged = True
    small_fit.stop_reason = "max_iter reached"
    small_fit.A[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        small_fit.variance_order()


def test_variance_order_numpy_rejects_out_of_range_model_idx(numpy_fit):
    for bad in (numpy_fit.num_models, -1):
        with pytest.raises(ValueError, match="out of range"):
            numpy_fit.variance_order(model_idx=bad)


def test_variance_order_numpy_rejects_non_int_model_idx(numpy_fit):
    with pytest.raises(TypeError, match="must be an int"):
        numpy_fit.variance_order(model_idx=0.0)
