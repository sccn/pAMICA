"""A reloaded multi-restart model refits over its original seeds (issue #307).

With ``n_restarts > 1`` and no explicit ``restart_seeds`` the seeds derive from
the constructor's ``seed``, while ``fit`` leaves ``self.seed`` on the winning
restart's. ``state_dict`` used to persist the winner's as ``config["seed"]``, so
a reloaded model searched ``winner, winner + 1, ...`` on its next ``fit``.

Real bundled sample EEG, on the PyTorch and MLX backends (MLX skips itself
without an Apple GPU). ``AMICA_NumPy`` has no ``state_dict``, and its
``fit`` derives the seeds from the constructor's on every call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pamica import AMICA
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

DATA_FILE = Path(__file__).resolve().parent.parent / "sample_data" / "eeglab_data.fdt"
NW = 32
FIELD = 30504
NMIX = 3
MAX_ITER = 5
# The second derived seed wins on this fixture, so the constructor's seed and
# the winner's differ. Measured on both backends at MAX_ITER: seed 54 leads the
# runner-up by 3.8e-4, far above float32 rounding of a likelihood near -3.26.
SEED = 53
SEARCH = [53, 54, 55]
WINNER = 54

BACKENDS = ["torch", "mlx"]

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing")


@pytest.fixture(scope="module")
def real_data() -> np.ndarray:
    X = load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD)
    return X.astype(np.float64)[:, :4096]


def _backend(name: str) -> tuple[Any, dict[str, Any]]:
    """The backend class and its device arguments, or skip this test."""
    if name == "torch":
        return AMICATorchNG, {"device": "cpu"}
    mx = pytest.importorskip("mlx.core", reason="MLX not installed")
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("no Apple GPU")
    from pamica.mlx_impl import AMICAMLXNG

    return AMICAMLXNG, {}


def _fit(model: Any, X: np.ndarray) -> Any:
    return model.fit(X, max_iter=MAX_ITER, verbose=False)


@pytest.fixture(scope="module", params=BACKENDS)
def searched(request, real_data) -> tuple[Any, dict[str, Any], Any]:
    """``(class, device arguments, fitted model)``; tests must not refit it."""
    cls, device = _backend(request.param)
    # A numpy integer, as a seed read from an array is: the payload must hold a
    # plain int for json (MLX) and torch.load(weights_only=True).
    model = cls(n_channels=NW, n_mix=NMIX, seed=np.int64(SEED), n_restarts=3, **device)
    _fit(model, real_data)
    assert model.restart_seeds_ == SEARCH
    assert model.seed == WINNER, "SEED must have a winner other than itself"
    return cls, device, model


def test_state_dict_separates_the_constructor_seed_from_the_winner(searched):
    _, _, model = searched
    state = model.state_dict()
    assert state["config"]["seed"] == SEED
    assert state["extra"]["winner_seed"] == WINNER
    assert type(state["config"]["seed"]) is int
    assert type(state["extra"]["winner_seed"]) is int


def test_reloaded_model_refits_over_the_original_seeds(searched, real_data):
    """Same seeds, likelihoods, winner and parameters as the first search, also
    after a second save and load."""
    cls, device, model = searched
    loaded = cls.from_state_dict(model.state_dict(), **device)
    assert loaded.seed == WINNER, "a loaded model reports the seed it came from"
    loaded = cls.from_state_dict(loaded.state_dict(), **device)
    assert loaded.seed == WINNER

    _fit(loaded, real_data)
    assert loaded.restart_seeds_ == SEARCH
    assert loaded.restart_lls_ == model.restart_lls_
    assert loaded.seed == WINNER
    np.testing.assert_array_equal(np.array(loaded.A), np.array(model.A))


def test_mlx_file_round_trip_keeps_both_seeds(real_data, tmp_path):
    """The ``.npz`` path JSON-encodes the seeds."""
    cls, _ = _backend("mlx")
    model = cls(n_channels=NW, n_mix=NMIX, seed=np.int64(SEED), n_restarts=3)
    _fit(model, real_data)
    path = tmp_path / "model.npz"
    model.save(str(path))
    loaded = cls.load(str(path))
    assert loaded.seed == WINNER
    assert _fit(loaded, real_data).restart_seeds_ == SEARCH


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrapper_file_round_trip_refits_over_the_original_seeds(
    backend, real_data, tmp_path
):
    """Through ``AMICA.save``/``AMICA.load``, refitting the loaded backend."""
    _, device = _backend(backend)
    model = AMICA(n_mix=NMIX, backend=backend, verbose=False, **device)
    model.fit(real_data, max_iter=MAX_ITER, seed=SEED, n_restarts=3)
    path = tmp_path / "model.pt"
    model.save(str(path))

    loaded = AMICA.load(str(path), **device)
    assert loaded.model_ is not None
    assert loaded.model_.seed == WINNER
    assert _fit(loaded.model_, real_data).restart_seeds_ == SEARCH


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_restart_seeds_round_trip_with_the_constructor_seed(
    backend, real_data
):
    """``restart_seeds`` overrides ``seed``, which may then be ``None``."""
    cls, device = _backend(backend)
    for seed in (None, 7):
        model = cls(
            n_channels=NW,
            n_mix=NMIX,
            seed=seed,
            n_restarts=1,
            restart_seeds=[SEED],
            **device,
        )
        _fit(model, real_data)
        state = model.state_dict()
        assert state["config"]["seed"] == seed
        loaded = cls.from_state_dict(state, **device)
        assert loaded.seed == SEED
        assert _fit(loaded, real_data).restart_seeds_ == [SEED]


def test_a_payload_without_the_winner_seed_still_loads(searched):
    """A save from before issue #307 holds the winner's seed in ``config`` and
    no ``winner_seed``: it loads as it always did."""
    cls, device, model = searched
    state = model.state_dict()
    del state["extra"]["winner_seed"]
    state["config"]["seed"] = WINNER
    loaded = cls.from_state_dict(state, **device)
    assert loaded.seed == WINNER
    assert loaded.restart_seeds_ == SEARCH
    np.testing.assert_array_equal(np.array(loaded.A), np.array(model.A))
