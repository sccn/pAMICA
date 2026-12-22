"""``AMICATorchNG`` reads its rejection statistic from the LLt stash (issue #298).

``do_reject`` thresholds the per-sample log-likelihood of the pre-update
parameters, as the reference does (``loglik``, filled by
``get_updates_and_likelihood`` and read by ``reject_data``, amica15.f90:1138).
The backend used to score the good set a second time to get it. The E-step has
already stashed the same values, so the fit now reads them from the stash.

Two properties are pinned on the full bundled EEG recording, for one and two
models: the fit is bit-identical to the code before the change (the statistic of
every pass, the samples it drops, and the resulting model), and a rejection
costs no E-step forward pass of its own.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from pamica.tests.pre_change import load_pre_change_package
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
MAX_ITER = 10
# The good set shrinks at each pass, so later blocks straddle the dropped
# samples and the last block is a partial one.
BLOCK = 4096

# A ``dev`` commit before issue #298 whose torch backend ran ``_sample_ll``.
PRE_CHANGE_COMMIT = "e712a015b8c17cca6f7e27059012b5cf47dcb6a7"

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def real_data() -> np.ndarray:
    data = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return data.astype(np.float64)


@pytest.fixture(scope="module")
def pre_change(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    return load_pre_change_package(
        PRE_CHANGE_COMMIT, "pamica_pre_298", tmp_path_factory.mktemp("pre_298")
    )


def _fit(cls: Any, data: np.ndarray, n_models: int) -> tuple[Any, list, list[int]]:
    """Fit ``cls`` with three rejection passes (iterations 2, 5 and 8).

    Returns the model, the ``(good_idx, statistic)`` pair each rejection pass
    received, and the sample count of every ``_forward`` call. Both recorders
    delegate to the real methods, so the fit is the production fit.
    """
    passes: list[tuple[torch.Tensor, torch.Tensor]] = []
    forwards: list[int] = []

    class Recording(cls):
        def _reject_outliers(self, ll_vec: torch.Tensor) -> None:
            passes.append((self.good_idx.clone(), ll_vec.clone()))
            super()._reject_outliers(ll_vec)

        def _forward(self, X: torch.Tensor) -> Any:
            forwards.append(X.shape[1])
            return super()._forward(X)

    model = Recording(
        n_channels=NW,
        n_models=n_models,
        n_mix=3,
        seed=42,
        device="cpu",
        dtype=torch.float64,
        block_size=BLOCK,
        do_reject=True,
        rejsig=3.0,
        rejstart=2,
        rejint=3,
        maxrej=3,
    )
    model.fit(data, max_iter=MAX_ITER, verbose=False)
    assert model.numrej == len(passes) == 3
    assert len(model.ll_history) == MAX_ITER
    return model, passes, forwards


@pytest.mark.parametrize("n_models", [1, 2])
def test_rejection_is_bit_identical_to_the_second_forward_pass(
    real_data: np.ndarray, pre_change: ModuleType, n_models: int
) -> None:
    """The stash gives every pass the statistic ``_sample_ll`` computed, so the
    rejected samples, the trajectory and the fitted model are unchanged."""
    old_cls = pre_change.AMICATorchNG
    assert hasattr(old_cls, "_sample_ll")  # the pin is the code before the change

    new, new_passes, _ = _fit(AMICATorchNG, real_data, n_models)
    old, old_passes, _ = _fit(old_cls, real_data, n_models)

    for (new_good, new_ll), (old_good, old_ll) in zip(
        new_passes, old_passes, strict=True
    ):
        assert torch.equal(new_good, old_good)
        assert torch.equal(new_ll, old_ll)
    assert new.good_idx.numel() < FIELD  # samples were dropped
    assert torch.equal(new.good_idx, old.good_idx)
    assert new.ll_history == old.ll_history
    for name in AMICATorchNG._PARAM_TENSORS:
        assert torch.equal(getattr(new, name), getattr(old, name)), name
    np.testing.assert_array_equal(new._llt_lht, old._llt_lht)
    np.testing.assert_array_equal(new._llt_lt, old._llt_lt)


@pytest.mark.parametrize("n_models", [1, 2])
def test_rejection_runs_no_forward_pass_of_its_own(
    real_data: np.ndarray, n_models: int
) -> None:
    """Every ``_forward`` call belongs to an iteration's E-step: one per block
    of the good set as it stood in that iteration, and none for a rejection."""
    model, passes, forwards = _fit(AMICATorchNG, real_data, n_models)

    # Passes run at the end of iterations 2, 5 and 8, so the good set holds
    # its size for 2, 3, 3 and then the remaining 2 iterations.
    sizes = [good.numel() for good, _ in passes] + [model.good_idx.numel()]
    assert sizes == sorted(set(sizes), reverse=True)  # every pass dropped samples
    expected = [
        min(BLOCK, n_good - start)
        for n_good, n_iter in zip(sizes, (2, 3, 3, 2), strict=True)
        for _ in range(n_iter)
        for start in range(0, n_good, BLOCK)
    ]
    assert forwards == expected
