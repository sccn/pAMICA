"""The iteration order against the native reference binary (issues #339, #345).

Opt-in (``AMICA_RUN_FORTRAN=1``) like the other binary-driven tests. The binary
is the pinned v0.3.3 release asset (:mod:`pamica.tests.native_oracle`), seeded
with pamica's own initialization through its ``load_*`` inputs and run with
``do_history`` on, so its mixing matrix after every iteration can be compared
with PyTorch's and NumPy's, iteration by iteration, together with the
log-likelihood trajectory.

The binary cannot load a sphere (:mod:`pamica.tests.native_oracle`), so every
fit here runs on the binary's own (issue #369). PyTorch's and NumPy's
eigendecompositions give spheres within 3.4e-15 and 1.1e-14 of it, up to 160
times the round-off of its largest entry, and the ``rho=1`` mixture described
below amplifies that: with its own sphere PyTorch's LL was off by 1.1e-6 at
iteration 9 of the A-freeze run on the weekly continuous integration (CI)
runner. The binary, seeded to carry PyTorch's sphere, is off from itself by
1.2e-6 at the same iteration. Its thread-to-thread noise leaves this out,
because the sphere does not depend on the thread count.

The comparison bound is the reference's own round-off noise in the same setup,
measured in the same test: the binary is run again with 2 and with 4 threads
instead of 1, which only changes the order of its reductions, and the floor is
the larger of the two deviations from the 1-thread run. On this
recording that noise grows quickly (one mixture shape sits at ``rho=1``, where
the location update divides by ``|y|``), so it is the honest floor; each backend
must stay within 10 times it. The multi-threaded runs are not reproducible from
one run to the next (their reduction order is scheduled at run time), so the
floor varies; the table gives its range over all pairings of at least 15 runs at
each thread count. Measured on an Apple M4 Pro (maximum over the trajectory,
PyTorch / NumPy against the binary, which are reproducible, then the binary
against itself):

=====================  =========================================  ================================================
configuration          LL deviation                               ``A`` deviation
=====================  =========================================  ================================================
decreases, 30 its      1.0e-4 / 6.3e-5 (floor 6.5e-5 to 1.4e-4)   1.4e-3 / 7.0e-4 (floor 7.7e-4 to 2.2e-3)
maxdecs ratchet        8.5e-6 / 7.2e-6 (floor 3.8e-6 to 1.5e-5)   4.1e-4 / 4.2e-4 (floor 1.8e-4 to 6.2e-4)
A-freeze, doscaling    4.6e-7 / 4.1e-7 (floor 9.3e-8 to 5.8e-7)   7.2e-6 / 6.9e-6 (floor 1.6e-6 to 4.7e-6)
A-freeze, no scaling   1.0e-6 / 1.1e-6 (floor 4.1e-7 to 1.2e-6)   8.8e-6 / 9.8e-6 (floor 5.0e-6 to 1.5e-5)
=====================  =========================================  ================================================

Before the fix the same comparisons were 1.4e-2 / 2.2e-1 (decreases),
1.3e-2 / 1.4e-1 (ratchet) and 6.1e-3 / 1.9e-1 (A-freeze), hundreds to tens of
thousands of times the floor; each test replays the pre-change PyTorch backend
(through :mod:`pamica.tests.pre_change`) as a control that the bound
discriminates. The control starts from the same normalized initial ``A`` as the
live backends (issue #341, which changed every trajectory through the
initialization alone), so it differs from them by the iteration order alone.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

from pamica.numpy_impl.core import AMICA as AMICA_NumPy
from pamica.torch_impl.core import AMICATorchNG
from pamica.torch_impl.utils import load_eeglab_data

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DATA_FILE = SAMPLE_DIR / "eeglab_data.fdt"
NW = 32
FIELD = 30504
NMIX = 3
SEED = 42
# The epic branch before issue #339: the order and freeze this change replaces.
PRE_CHANGE_COMMIT = "5b6ae4f69eacf6aa18002ce336ed904f73438516"
# Each backend within this many times the reference's own round-off noise.
NOISE_FACTOR = 10.0
# The thread counts whose deviation from the 1-thread run sets the floor.
_FLOOR_THREADS = (2, 4)
# The pre-change code at least this many times the noise, so the bound above
# discriminates.
CONTROL_FACTOR = 100.0

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("AMICA_RUN_FORTRAN") != "1",
        reason="opt-in Fortran-binary integration test (set AMICA_RUN_FORTRAN=1)",
    ),
    pytest.mark.skipif(not DATA_FILE.exists(), reason="sample data missing"),
]

# The reference's input.param optimizer, no Newton, block size pinned on both
# sides; pamica keyword -> reference keyword where the names differ.
_OPT: Dict[str, Any] = dict(
    block_size=512,
    lrate=0.05,
    lratefact=0.5,
    rholrate=0.05,
    rholratefact=0.5,
    rho0=1.5,
    minrho=1.0,
    maxrho=2.0,
    invsigmin=0.0,
    invsigmax=100.0,
    do_newton=False,
    newt_start=50,
    newtrate=1.0,
    newt_ramp=10,
    maxdecs=5,
    doscaling=True,
)
_CONFIGS: Dict[str, Dict[str, Any]] = {
    # lrate 0.5 overshoots from iteration 7 on, 8 decreases in 30 iterations.
    "decreases": dict(lrate=0.5),
    # maxdecs=2 completes cycles that ratchet the lrate ceiling, and with
    # newt_start=1 the rho-rate ceiling too (amica15.f90:1066-1068).
    "ratchet": dict(lrate=0.5, maxdecs=2, newt_start=1),
    # share_comps off: A is held on iterations 3-5 and 10-15 (amica15.f90:1803).
    "freeze": dict(share_start=3, share_iter=10),
    "freeze-noscaling": dict(share_start=3, share_iter=10, doscaling=False),
}


@pytest.fixture(scope="module")
def X() -> np.ndarray:
    return load_eeglab_data(str(DATA_FILE), data_dim=NW, field_dim=FIELD).astype(
        np.float64
    )


@pytest.fixture(scope="module")
def pre(tmp_path_factory):
    """The package before this change, imported beside the live one."""
    from pamica.tests.pre_change import load_pre_change_package

    return load_pre_change_package(
        PRE_CHANGE_COMMIT, "pamica_pre339", tmp_path_factory.mktemp("pre339")
    )


def _cfg(name: str) -> Dict[str, Any]:
    return {**_OPT, **_CONFIGS[name]}


def _reference_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    params = {k: v for k, v in cfg.items() if k not in ("maxdecs", "doscaling")}
    params.update(
        max_decs=cfg["maxdecs"],
        do_newton=int(cfg["do_newton"]),
        doscaling=int(cfg["doscaling"]),
        do_opt_block=0,
        do_reject=0,
        share_comps=0,
        scalestep=1,
        do_history=1,
        histstep=1,
    )
    return params


def _torch(cls: Any, cfg: Dict[str, Any]) -> Any:
    return cls(
        n_channels=NW,
        n_mix=NMIX,
        seed=SEED,
        device="cpu",
        dtype=torch.float64,
        keep_best=False,
        **cfg,
    )


def _share_sphered_data(
    model: Any, X: np.ndarray, mean: np.ndarray, S: np.ndarray
) -> None:
    """Fit ``model`` to the recording as the reference centered and sphered it.

    The model's own preprocessing runs first and its sphere must agree with the
    reference's ``S`` to 1e-12; ``S`` and the data it gives then replace the
    model's, so the fits start from the reference's state to the last bit
    (issue #369).
    """
    is_numpy = isinstance(model, AMICA_NumPy)
    name = "_preprocess_data" if is_numpy else "_preprocess"
    original = getattr(model, name)

    def preprocess(data: np.ndarray) -> Any:
        original(data)
        assert np.abs(np.asarray(model.sphere) - S).max() < 1e-12
        sphered = S @ (X - mean[:, None])
        if is_numpy:
            model.sphere, model.data = S.copy(), sphered
            return None
        model.sphere = torch.from_numpy(S.copy())
        return torch.from_numpy(sphered)

    setattr(model, name, preprocess)


def _with_history(model: Any, get_a) -> List[np.ndarray]:
    """``A`` in the reference layout after every real ``_update_parameters``
    call (a call-recording spy that calls straight through)."""
    out: List[np.ndarray] = []
    original = model._update_parameters

    def spy(*args):
        result = original(*args)
        out.append(get_a())
        return result

    model._update_parameters = spy
    return out


def _deviation(
    ll: List[float], a: List[np.ndarray], ref_ll: np.ndarray, ref_a: Dict[int, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-iteration |LL| and max |A| deviation over the common iterations."""
    n = min(len(ll), len(ref_ll))
    dll = np.abs(np.asarray(ll[:n]) - ref_ll[:n])
    da = np.array(
        [np.abs(a[i] - ref_a[i + 1]).max() for i in range(len(a)) if i + 1 in ref_a]
    )
    return dll, da


def _decreases(ll) -> List[int]:
    return [i for i in range(1, len(ll)) if ll[i] < ll[i - 1]]


def _run(name: str, X: np.ndarray, workdir: Path, max_iter: int, pre: Any) -> dict:
    """The reference (1, 2 and 4 threads), PyTorch, NumPy and the pre-change
    PyTorch, all from one seeded state and one sphere, the reference's."""
    from pamica.tests.native_oracle import (
        history_mixing,
        reference_mixing,
        run_seeded_reference,
        seed_from_torch,
    )

    cfg = _cfg(name)
    init = _torch(AMICATorchNG, cfg)
    init._preprocess(X)
    init._initialize_parameters()
    state = seed_from_torch(init)
    ref: Dict[int, Any] = {}
    spheres: Dict[int, np.ndarray] = {}
    for threads in (1, *_FLOOR_THREADS):
        wd = workdir / f"t{threads}"
        out = run_seeded_reference(
            state,
            DATA_FILE,
            wd,
            n_samples=FIELD,
            max_iter=max_iter,
            threads=threads,
            **_reference_params(cfg),
        )
        n = int((out.LL != 0).sum())
        ref[threads] = (out.LL[:n], history_mixing(wd, NW, NW))
        spheres[threads] = out.S
        assert np.abs(out.S - init.sphere.numpy()).max() < 1e-12

    S = spheres[1]  # of the run every fit below is compared with
    fits = {}
    t = _torch(AMICATorchNG, cfg)
    _share_sphered_data(t, X, state.mean, S)
    t_a = _with_history(t, lambda: reference_mixing(t.A.numpy()))
    t.fit(X, max_iter=max_iter, verbose=False)
    fits["torch"] = (list(t.ll_history), t_a)

    numpy_cfg = {k: v for k, v in cfg.items() if k not in ("maxdecs", "share_iter")}
    if "share_iter" in cfg:
        numpy_cfg["share_int"] = cfg["share_iter"]
    n = AMICA_NumPy(
        num_models=1,
        num_mix=NMIX,
        seed=SEED,
        max_iter=max_iter,
        use_tqdm=False,
        do_opt_block=False,
        writestep=10**7,
        outdir=str(workdir / "np"),
        max_decs=cfg["maxdecs"],
        **numpy_cfg,
    )
    # The NumPy backend draws its own initialization from a different
    # generator and keeps any parameter already set, so seed it the same way.
    for attr in ("A", "mu", "beta", "rho", "alpha", "gm", "c"):
        setattr(n, attr, getattr(init, attr).numpy().copy())

    def numpy_mixing() -> np.ndarray:
        assert n.A is not None, "the NumPy backend was seeded with A above"
        return reference_mixing(n.A)

    _share_sphered_data(n, X, state.mean, S)
    n_a = _with_history(n, numpy_mixing)
    n.fit(X)
    fits["numpy"] = ([float(v) for v in n.ll], n_a)

    from pamica.tests.pre_change import with_normalized_initial_mixing

    old = _torch(with_normalized_initial_mixing(pre.torch_impl.core.AMICATorchNG), cfg)
    _share_sphered_data(old, X, state.mean, S)
    old_a = _with_history(old, lambda: reference_mixing(old.A.numpy()))
    old.fit(X, max_iter=max_iter, verbose=False)
    fits["pre-change"] = (list(old.ll_history), old_a)
    return {"ref": ref, "fits": fits}


def _floor(run: dict) -> Tuple[float, float]:
    """The reference's own round-off noise: the largest deviation of a 2- or
    4-thread run from the 1-thread run, so no single reduction order sets it."""
    ll1, a1 = run["ref"][1]
    floor_ll = floor_a = 0.0
    for threads in _FLOOR_THREADS:
        ll_t, a_t = run["ref"][threads]
        dll, da = _deviation(list(ll_t), [a_t[i] for i in sorted(a_t)], ll1, a1)
        floor_ll = max(floor_ll, float(dll.max()))
        floor_a = max(floor_a, float(da.max()))
    return floor_ll, floor_a


def _check_against_floor(run: dict) -> None:
    ref_ll, ref_a = run["ref"][1]
    floor_ll, floor_a = _floor(run)
    assert 0.0 < floor_ll and 0.0 < floor_a, "the reference noise was not measured"
    print(f"reference noise floor: LL {floor_ll:.2e}, A {floor_a:.2e}")
    for backend in ("torch", "numpy"):
        ll, a = run["fits"][backend]
        assert len(ll) == len(ref_ll), f"{backend} ran {len(ll)} iterations"
        dll, da = _deviation(ll, a, ref_ll, ref_a)
        print(f"{backend}: LL {dll.max():.2e}, A {da.max():.2e}")
        assert dll.max() <= NOISE_FACTOR * floor_ll, (
            f"{backend}: LL off by {dll.max():.2e}, reference noise {floor_ll:.2e}"
        )
        assert da.max() <= NOISE_FACTOR * floor_a, (
            f"{backend}: A off by {da.max():.2e}, reference noise {floor_a:.2e}"
        )
    ll, a = run["fits"]["pre-change"]
    dll, da = _deviation(ll, a, ref_ll, ref_a)
    print(f"pre-change: LL {dll.max():.2e}, A {da.max():.2e}")
    assert max(dll.max() / floor_ll, da.max() / floor_a) > CONTROL_FACTOR, (
        "the pre-change code also sits at the noise floor: the configuration "
        "does not exercise this change"
    )


# --- #339: the decrease response before the update --------------------------


@pytest.mark.parametrize("name", ["decreases", "ratchet"])
def test_decrease_response_matches_the_reference(name, X, pre, tmp_path):
    """With the likelihood-decrease response ahead of the update, PyTorch and
    NumPy see the reference's decreases on the same iterations and track its
    likelihood and mixing matrix at its own round-off noise through 30
    iterations of overshooting (issue #339)."""
    run = _run(name, X, tmp_path, 30, pre)
    ref_ll, _ = run["ref"][1]
    ref_decreases = _decreases(ref_ll)
    assert len(ref_decreases) >= 3, "the configuration no longer overshoots"
    if name == "ratchet":
        # A maxdecs=2 cycle completes past newt_start=1: both ceilings ratchet.
        numdecs, cycles = 0, 0
        for i in ref_decreases:
            numdecs += 1
            if numdecs >= 2:
                cycles, numdecs = cycles + 1, 0
        assert cycles >= 1
    for backend in ("torch", "numpy"):
        ll, _ = run["fits"][backend]
        assert _decreases(ll) == ref_decreases, backend
    _check_against_floor(run)


# --- #345: the A-freeze without sharing ---------------------------------------


@pytest.mark.parametrize("name", ["freeze", "freeze-noscaling"])
def test_a_freeze_without_sharing_matches_the_reference(name, X, pre, tmp_path):
    """With ``share_comps`` off, the reference holds ``A`` on iterations 3-5
    and 10-15 (``share_start=3``, ``share_iter=10``), and so do PyTorch and
    NumPy, tracking it at its own round-off noise (issue #345).

    Read straight off the binary's own history first: its ``A`` is unchanged
    on exactly those iterations (to the rescale's round-off with
    ``doscaling`` on), which is the reference behavior this change adopts.
    """
    k = 16
    run = _run(name, X, tmp_path, k, pre)
    expected = [i for i in range(1, k + 1) if i >= 3 and i % 10 <= 5]
    assert expected == [3, 4, 5, 10, 11, 12, 13, 14, 15]
    scaling = _cfg(name)["doscaling"]

    def held(steps: List[float]) -> List[int]:
        # With doscaling on, a held iteration still renormalizes A: the
        # reference's own A moves by up to 3.3e-16 there.
        bound = 8 * np.finfo(np.float64).eps if scaling else 0.0
        return [i + 2 for i, step in enumerate(steps) if step <= bound]

    _, ref_a = run["ref"][1]
    ref_steps = [np.abs(ref_a[i + 1] - ref_a[i]).max() for i in range(1, k)]
    assert held(ref_steps) == expected
    for backend in ("torch", "numpy"):
        _, a = run["fits"][backend]
        steps = [np.abs(a[i + 1] - a[i]).max() for i in range(k - 1)]
        assert held(steps) == expected, backend
        if not scaling:
            for itf in expected:
                np.testing.assert_array_equal(a[itf - 1], a[itf - 2])
    _check_against_floor(run)
