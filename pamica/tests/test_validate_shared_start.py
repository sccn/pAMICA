"""The harness's shared-start comparison (issue #359).

From independent starts the harness's log-likelihood gap includes the
start-to-start spread. The shared-start run loads pamica's own initial state
into the reference, which leaves the difference between the implementations.
The checks of the written state and of the report need no binary; the
comparison itself runs the reference (opt-in, ``AMICA_RUN_FORTRAN=1``).
"""

import os
from dataclasses import replace

import numpy as np
import pytest

import pamica.validate as validate
from pamica import AMICA_NumPy
from pamica.native.seed_state import write_seed_files

SEED = 42
NW, NMIX = 32, 3


@pytest.fixture(scope="module")
def sample():
    return validate.load_sample_data()


@pytest.fixture(scope="module")
def state(sample):
    data, params = sample
    return validate.shared_start_state(data, params, SEED)


# --- the state the reference is given ----------------------------------------


def test_written_state_is_the_start_the_backends_fit_from(sample, state, tmp_path):
    """The files read back as the reference reads them (float64, column-major,
    component ``k`` in column ``k`` of ``A``) hold the initial parameters of a
    backend that shares no initialization code with the PyTorch one the state is
    taken from."""
    data, params = sample
    settings = write_seed_files(state, tmp_path)
    assert settings["load_A"] == settings["load_c"] == 1
    assert settings["load_sphere"] == settings["load_comp_list"] == 0

    # What AMICA_NumPy.fit does before its first iteration.
    model = AMICA_NumPy(seed=SEED, num_mix=NMIX, rho0=params["rho0"])
    model.data_dim, model.num_samples = data.shape
    model.num_comps = NW
    model._preprocess_data(data.astype(np.float64))
    model._initialize_parameters()
    assert model.A is not None

    def read(name, shape):
        raw = np.fromfile(tmp_path / name, dtype="<f8")
        return raw.reshape(shape, order="F")

    np.testing.assert_array_equal(read("A", (NW, NW)), model.A.T)
    np.testing.assert_array_equal(read("mu", (NMIX, NW)), model.mu)
    np.testing.assert_array_equal(read("sbeta", (NMIX, NW)), model.beta)
    np.testing.assert_array_equal(read("rho", (NMIX, NW)), model.rho)
    np.testing.assert_allclose(
        read("mean", (NW,)), data.astype(np.float64).mean(axis=1), rtol=1e-9
    )
    # A transposed A would go unnoticed if the draw were symmetric.
    assert np.abs(state.A - state.A.T).max() > 1e-4


# --- the command line and the report -----------------------------------------


def test_shared_start_is_on_by_default():
    parser = validate.build_parser()
    assert parser.parse_args([]).shared_start is True
    assert parser.parse_args(["--no-shared-start"]).shared_start is False


def test_report_adds_the_section_only_with_a_shared_start(sample, tmp_path, capsys):
    """Two real two-iteration fits from different seeds stand in for the
    independent pair, and one of them against itself for the shared pair: the
    section shows both, and without it the report is the four-section one."""
    data, params = sample
    params = {**params, "max_iter": 2}
    fit = validate.run_backend("torch", data[:, :4096], params, tmp_path, SEED)
    other = validate.run_backend("torch", data[:, :4096], params, tmp_path, 7)
    independent = validate.compare_results(other, fit)
    shared = validate.compare_results(fit, fit)
    capsys.readouterr()

    validate.print_comparison_report(independent, other, fit)
    plain = capsys.readouterr().out
    validate.print_comparison_report(independent, other, fit, shared_comparison=shared)
    full = capsys.readouterr().out

    assert "STARTING-POINT" not in plain
    closing = "\n" + "=" * 70 + "\n"
    body = plain.removesuffix(closing)
    assert full.startswith(body) and full.endswith(closing)
    section = full.removeprefix(body)
    row = next(ln for ln in section.splitlines() if "LL Difference" in ln)
    assert row.split()[2:] == [f"{independent['ll_difference']:.2e}", "0.00e+00"]
    # The recorded spread is for 100 iterations, so a 2-iteration run omits it.
    assert "standard deviation" not in section

    table = validate.format_shared_start_summary([("torch", shared)])
    assert table.splitlines()[-1].startswith("| PyTorch | 0.00e+00 | 1.00000000 |")


def test_seed_spread_note_is_limited_to_the_recorded_run_length():
    note = validate.seed_spread_note(validate.SEED_SPREAD_ITERS)
    assert note is not None and "2.6e-04 over 8 seeds" in note
    assert validate.seed_spread_note(validate.SEED_SPREAD_ITERS + 100) is None


# --- against the reference ---------------------------------------------------


needs_reference = pytest.mark.skipif(
    os.environ.get("AMICA_RUN_FORTRAN") != "1",
    reason="opt-in Fortran-binary integration test (set AMICA_RUN_FORTRAN=1)",
)


@needs_reference
def test_a_run_that_discards_the_loaded_start_is_rejected(
    sample, state, tmp_path, capsys
):
    """A NaN ``mu`` makes the first likelihood NaN, and the binary answers by
    drawing its own ``A``; that run must not be reported as a shared start."""
    data, params = sample
    broken = replace(state, mu=np.full_like(state.mu, np.nan))
    result = validate.run_fortran_amica(
        data, {**params, "max_iter": 3}, tmp_path, SEED, initial_state=broken
    )
    assert result is None
    assert "restarted from its own draw" in capsys.readouterr().out


@needs_reference
def test_shared_start_gap_is_far_below_the_independent_one(sample, state, tmp_path):
    """At the harness defaults the measured gaps are 2.7e-4 from independent
    starts and 1.6e-6 from a shared one, with a correlation of 0.99999993."""
    data, params = sample
    params = {**params, "max_iter": 100}
    fit = validate.run_backend("torch", data, params, tmp_path, SEED)
    free = validate.run_fortran_amica(data, params, tmp_path, SEED)
    seeded = validate.run_fortran_amica(
        data, params, tmp_path, SEED, initial_state=state
    )
    assert free is not None and seeded is not None
    independent = validate.compare_results(free, fit)
    shared = validate.compare_results(seeded, fit)

    assert shared["ll_difference"] < 1e-5
    assert shared["ll_difference"] < independent["ll_difference"] / 20
    assert shared["min_correlation"] > 0.99999
    assert 1 - shared["mean_correlation"] < (1 - independent["mean_correlation"]) / 1e3
    assert shared["amari_distance"] < independent["amari_distance"] / 20

    # The runs were configured identically apart from the loaded state.
    def settings(run):
        lines = (tmp_path / run / "input.param").read_text().splitlines()
        return dict(ln.split(None, 1) for ln in lines if ln.strip())

    a, b = settings("fortran_run"), settings("fortran_run_shared_start")
    changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert "load_A" in changed
    assert all(k == "indir" or k.startswith("load_") for k in changed)
