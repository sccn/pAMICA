"""``benchmarks/reproduce_table1.py`` prints paper.md's own Table 1 (issue #374).

The script used to carry a second copy of the claims, which went stale when the
table was re-measured. These tests read the real ``paper.md`` and print the
reports recorded by the full Table 1 runs (issue #351), so no fit runs here.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PAPER = _REPO / "paper.md"
_RECORDED = _REPO / ".context" / "issue-351" / "raw"


def _load_script():
    path = _REPO / "benchmarks" / "reproduce_table1.py"
    spec = importlib.util.spec_from_file_location("reproduce_table1", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


table1 = _load_script()

# The current Table 1 as the terminal shows it. A deliberate change of the
# paper's table updates this too; the script itself needs no edit.
EXPECTED = {
    "Single | Log-likelihood gap (on002718)": "6e-6, both at -3.6993",
    "Single | Component correlation (on002718)": "0.9996 (Fortran vs Fortran 0.998)",
    "Single | Amari distance (bundled)": "0.011 (5 run pairs); 0.004 (50 pairs)",
    "Single | Score functions; sufficient statistics": (
        "<= 2e-15 absolute; 3e-16 relative"
    ),
    "Multi | Correlation, one run: cross; within-Fortran": "0.632; 0.626 (sd 0.04)",
    "Multi | Amari, one run: cross; within-Fortran": "0.172; 0.166 (sd 0.02)",
    "Multi | Ensemble agreement, cross - within-Fortran": (
        "correlation +0.006 (p=0.88); Amari +0.005 (p=0.051)"
    ),
    "Multi | Ensemble log-likelihood: Fortran; pamica": (
        "-3.3543; -3.3541 (Kolmogorov-Smirnov p=0.83)"
    ),
}


def _print_reports(paper) -> None:
    """Print both tiers' reports from the recorded full-protocol runs."""
    bundled = json.loads((_RECORDED / "table1_bundled/report.json").read_text())
    external = json.loads((_RECORDED / "table1_external/report.json").read_text())
    b, e = bundled["bundled"], external["external"]
    table1.print_bundled_report(
        b["n_channels"],
        b["n_frames"],
        b["single_model"],
        b["multimodel"],
        b["score_functions"],
        paper,
    )
    table1.print_external_report(
        e["n_channels"], e["n_frames"], e["single_model"], paper
    )


def _printed_claims(out: str) -> dict[str, str]:
    pairs = re.findall(r"^Row: (.*)\n  paper:    (.*)$", out, re.MULTILINE)
    assert len(pairs) == len(dict(pairs)), "a Table 1 row was printed twice"
    return dict(pairs)


def _edited_paper(tmp_path: Path, old: str, new: str) -> Path:
    """A copy of the real paper.md with one unique string replaced."""
    text = _PAPER.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} is not unique in paper.md"
    path = tmp_path / "paper.md"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_every_paper_row_parses():
    table = table1.load_paper_table1()
    assert {" | ".join(key): value for key, value in table.items()} == EXPECTED
    assert set(table) == set(table1.TABLE1_ROWS)


def test_reports_print_the_paper_values(capsys):
    """Both reports together print all eight rows, each with the paper's value."""
    _print_reports(table1.load_paper_table1())
    assert _printed_claims(capsys.readouterr().out) == EXPECTED


def test_edited_cell_reaches_the_report(tmp_path, capsys):
    paper = _edited_paper(
        tmp_path, "| 0.632; 0.626 (sd 0.04) |", "| 0.712; $7\\times10^{-1}$ |"
    )
    _print_reports(table1.load_paper_table1(paper))
    row = "Multi | Correlation, one run: cross; within-Fortran"
    assert _printed_claims(capsys.readouterr().out) == {
        **EXPECTED,
        row: "0.712; 7e-1",
    }


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("$6\\times10^{-6}$, both", "$6 \\times 10^{-6}$,  both"),
        ("| Single | Log-likelihood gap", "  | Single | Log-likelihood gap"),
        ("|---|---|---|\n| Single", "| :--- | :-: | ---: |\n| Single"),
        (
            "| Regime | Metric (dataset) |",
            "Regime | Metric (dataset) | Result (mean)\n\n| Regime | Metric (dataset) |",
        ),
    ],
    ids=["spaced-latex", "indented-row", "aligned-separator", "header-in-prose"],
)
def test_equivalent_markup_parses_the_same(tmp_path, old, new):
    paper = _edited_paper(tmp_path, old, new)
    assert table1.load_paper_table1(paper) == table1.load_paper_table1()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("| Amari distance (bundled) |", "| Amari index |", "no result for"),
        ("| 0.172; 0.166 (sd 0.02) |", "| |", "no result for"),
        ("| 0.172; 0.166 (sd 0.02) |", "| 0.172 | 0.166 |", "malformed"),
        ("| Amari distance (bundled) |", "| Component correlation (on002718) |", "dup"),
        ("| Regime | Metric (dataset) |", "| Regime | Metric |", "no table"),
        ("$6\\times10^{-6}$", "$\\frac{6}{10}$", "unsupported LaTeX"),
    ],
    ids=["renamed", "empty", "extra-cell", "duplicate", "header", "latex"],
)
def test_unusable_table_raises(tmp_path, old, new, message):
    paper = _edited_paper(tmp_path, old, new)
    with pytest.raises(ValueError, match=message):
        table1.load_paper_table1(paper)


def test_main_rejects_a_bad_table_before_any_side_effect(tmp_path, monkeypatch):
    """The table is read before the output directory and the binary: with the
    order reversed, the missing binary would raise ``FileNotFoundError``."""
    paper = _edited_paper(tmp_path, "| Amari distance (bundled) |", "| Amari index |")
    monkeypatch.setattr(table1, "PAPER_MD", paper)
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="no result for"):
        table1.main(
            ["--out-dir", str(out_dir), "--fortran-binary", str(tmp_path / "absent")]
        )
    assert not out_dir.exists()
