"""Pin adaptive-PDF switch vs component-sharing hook ordering (issue #320).

On iterations where both the extended-Infomax adaptive PDF switch
(``_choose_pdfs``, ``pdftype=1``) and component sharing
(``_identify_shared_comps``, ``share_comps=True``) are due, both
``AMICATorchNG`` and ``AMICAMLXNG`` run ``_choose_pdfs`` BEFORE
``_identify_shared_comps``. Because component sharing does not synchronize
``pdtype`` across merged components, switching first lets a pair that merges
on the same iteration get independently re-evaluated kurtosis on that pass.

``AMICA_NumPy`` implements only ``pdftype=0`` (it raises ``NotImplementedError``
for ``pdftype=1``), so it has no adaptive-PDF switch hook to order.

Real bundled sample EEG only, no synthetic data or mocks (``.rules/testing.md``):
the only instrumentation is a call-recording pass-through wrapper around the
real ``_choose_pdfs`` and ``_identify_shared_comps`` methods. Cross-backend by
design (``.rules/backend_parity.md``): PyTorch and NumPy always run; MLX skips
per test (``pytest.importorskip`` plus an Apple-GPU guard), never the module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from pamica.numpy_impl.core import AMICA as AMICA_NumPy
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
N_SAMPLES = 4096
SEED = 3
BLOCK = 1024
MAX_ITER = 10

# Both schedules start at 1-based iteration 2 and repeat every 7 iterations
# (7 is schedule.SHARE_ITER_MIN), so both hooks fire together on 0-based
# iterations 1 and 8 (1-based iterations 2 and 9) within MAX_ITER=10.
COFIRE_START = 2
COFIRE_INT = 7
EXPECTED_EVENTS: List[Tuple[int, str]] = [
    (1, "choose_pdfs"),
    (1, "identify_shared_comps"),
    (8, "choose_pdfs"),
    (8, "identify_shared_comps"),
]

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def sample_eeg() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return data[:, :N_SAMPLES].astype(np.float64)


def _mlx_class():
    """``AMICAMLXNG``, or skip this test (never the whole module)."""
    mlx_core = pytest.importorskip(
        "pamica.mlx_impl.core", reason="MLX not installed (Apple Silicon only)"
    )
    if mlx_core.mx.default_device().type != mlx_core.mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")
    return mlx_core.AMICAMLXNG


def _build_model(backend: str) -> Any:
    if backend == "torch":
        cls: Any = AMICATorchNG
    elif backend == "mlx":
        cls = _mlx_class()
    else:
        raise ValueError(f"Unexpected backend: {backend}")
    return cls(
        n_channels=NW,
        n_models=2,
        n_mix=1,
        pdftype=1,
        kurt_start=COFIRE_START,
        kurt_int=COFIRE_INT,
        num_kurt=2,
        share_comps=True,
        share_start=COFIRE_START,
        share_iter=COFIRE_INT,
        comp_thresh=0.99,
        seed=SEED,
        block_size=BLOCK,
        min_dll=0.0,
        min_nd=0.0,
    )


def _run_and_record_hooks(
    backend: str, X: np.ndarray
) -> Tuple[Any, List[Tuple[int, str]]]:
    model = _build_model(backend)
    events: List[Tuple[int, str]] = []
    orig_choose = model._choose_pdfs
    orig_share = model._identify_shared_comps

    def spy_choose(x: Any) -> Any:
        events.append((model.iteration, "choose_pdfs"))
        return orig_choose(x)

    def spy_share() -> Any:
        events.append((model.iteration, "identify_shared_comps"))
        return orig_share()

    model._choose_pdfs = spy_choose
    model._identify_shared_comps = spy_share
    model.fit(X, max_iter=MAX_ITER, verbose=False)
    return model, events


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_pdf_switch_before_share_merge(backend: str, sample_eeg: np.ndarray) -> None:
    model, events = _run_and_record_hooks(backend, sample_eeg)

    assert model.stop_reason == "max_iter"
    assert events == EXPECTED_EVENTS
    assert model.n_kurt_done == 2
    assert len(model.shared_components()) > 0


def test_torch_and_mlx_hook_order_agree(sample_eeg: np.ndarray) -> None:
    _mlx_class()  # Skip cleanly when MLX / Apple GPU is unavailable.
    _, torch_events = _run_and_record_hooks("torch", sample_eeg)
    _, mlx_events = _run_and_record_hooks("mlx", sample_eeg)

    assert torch_events == EXPECTED_EVENTS
    assert mlx_events == EXPECTED_EVENTS
    assert torch_events == mlx_events


def test_numpy_has_no_adaptive_pdf_switch() -> None:
    """Document why AMICA_NumPy is excluded: it has no pdftype=1 hook."""
    with pytest.raises(NotImplementedError, match="pdftype=0"):
        AMICA_NumPy(num_models=2, num_mix=1, pdftype=1, share_comps=True)
