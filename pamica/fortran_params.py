"""Translator from the Fortran ``input.param`` text format to pamica parameters
(issue #132).

The reference Fortran binary (``amica15.f90``) and ``AMICA.from_params_file``
(``amica.py``) both configure a run from a parameter file, but they use two
different formats and, for a handful of settings, two different spellings of
the same keyword. This module parses the literal Fortran text format --
whitespace-separated ``key value`` lines, ``#`` full-line comments, ints/
floats/strings, boolean flags as ``0``/``1`` -- into a dict of pamica
constructor/``fit()`` keyword arguments (see below), which
``AMICA.from_params_file`` applies the same way it already applies a JSON
parameter file, so a single ``input.param`` can drive both implementations
for a parity run instead of maintaining a hand-translated JSON copy.

This is a translator, not a second parameter-handling implementation: no
constructor/backend logic lives here, only ``key value`` text -> dict, plus
the renames documented below. The mapping was built by reading every
``case('...')`` arm of ``amica15.f90``'s ``get_cmd_args`` (~amica15.f90:3100-
3700) against ``pamica.torch_impl.core.AMICATorchNG``'s constructor and
``validate_implementations.py``'s ``_NG_PARAMS``/``_HANDLED_KEYS``, the
authoritative pamica-side parameter names.

The output dict's keys target the actual Python call surface --
``AMICA.fit``'s named parameters (``max_iter``, ``lrate``, ``do_mean``,
``do_sphere``, ``do_newton``) and ``AMICATorchNG`` constructor keywords --
because ``AMICA.from_params_file`` forwards this dict into ``fit()`` as
per-call defaults (see ``amica.py``). A key that does not spell one of those
names exactly would silently fail to forward (or raise ``TypeError`` if
forwarded blindly), so where the JSON schema (``sample_params.json``) itself
spells a setting differently from the constructor, this module targets the
*constructor's* spelling, not the JSON schema's.

``FORTRAN_TO_PAMICA_KEY`` lists every Fortran keyword this module can
translate (61 keys covering 60 distinct pamica-side names -- Fortran accepts
both ``num_mix_comps`` and ``num_mix`` for the same setting). Of those, three
are renamed because Fortran spells them differently from the pamica-side
name:

======================  =========================  ================================
Fortran keyword         pamica key                 Note
======================  =========================  ================================
``min_grad_norm``       ``min_nd``                 matches ``AMICATorchNG.min_nd``
``max_decs``            ``maxdecs``                matches ``AMICATorchNG.maxdecs``
``numrej``              ``maxrej``                 matches ``AMICATorchNG.maxrej``
======================  =========================  ================================

``num_mix_comps``/``num_mix`` both collapse to the pamica key ``num_mix``,
which is not itself a constructor keyword (the constructor takes ``n_mix``);
``AMICA.from_params_file`` reads ``num_mix``/``num_models`` directly to size
the instance at construction time (unchanged pre-existing behavior), so
those two keys are consumed *before* the rest of the dict ever reaches
``fit()``'s per-call-default merge. ``share_iter`` is **not** renamed here --
it already matches ``AMICATorchNG.share_iter`` exactly, so this table has no
entry for it. ``sample_params.json``'s own JSON schema instead spells the
same setting ``share_int``; ``read_params_file``'s ``JSON_ALIAS_TO_CANONICAL``
table (below) is what maps that JSON-schema spelling -- and the JSON
schema's ``max_decs``/``min_grad_norm`` spellings for the two renamed
settings above -- to the canonical names on the way in, not this
Fortran-keyword table.

Every other translated key keeps its Fortran spelling.

The reader translates every keyword *some* pamica backend can honor, and each
consumer warns about what *it* cannot apply. That matters for the periodic
output keywords, which are identity mappings (issue #312):

- ``writestep`` sets the checkpoint cadence on every array backend. The NumPy
  backend writes its results to ``outdir`` in the Fortran layout. The PyTorch
  and MLX backends write a reloadable state to ``fit``'s ``checkpoint_dir``;
  without one, ``AMICA.fit`` names ``writestep`` in its "not applied" warning.
- ``do_history``/``histstep`` (a separate copy of the parameters per snapshot)
  exist only on the NumPy backend, so ``AMICA.fit`` always names them there.
  PyTorch and MLX checkpoints already keep one file per iteration written.

``fix_init`` is an identity mapping to every array backend's constructor
keyword (issue #312).

``FORTRAN_UNSUPPORTED_KEYS`` lists the remaining 28 keywords the Fortran
parser accepts (warm-start file switches, per-family EM freeze toggles, FIR/DFT
pre-filtering, console reporting, ...) that this module does not translate,
each with its reason. A few have a pamica counterpart that a parameter file
cannot express, such as ``fit(init_state=...)`` for the ``load_*`` switches.
These are *deliberately* unmapped, not missed, and
``read_fortran_param_file`` warns about them by name rather than dropping
them in silence. A keyword absent from *both* dicts is not a Fortran keyword this module knows about at all (a typo, or a
different ``amica15.f90`` revision than the one bundled here) and is also
warned about, separately.

``read_params_file`` (issue #304) is the single params-file entry point every
backend should use: it JSON-decodes a file whose first non-whitespace
character is ``{``/``[`` (the JSON top level must be an object) and otherwise
parses it as Fortran text via :func:`read_fortran_param_file`, so either
format lands on the same canonical pamica keys. A JSON file's own keys pass
through ``JSON_ALIAS_TO_CANONICAL`` -- pamica's JSON schema
(``sample_params.json``, ``numpy_impl/params.json``) spells five settings
differently from the canonical/constructor name (the same three Fortran
renames above, plus ``share_int`` for ``share_iter``, which is JSON-schema-
only -- Fortran's own spelling already matches the canonical name). A JSON
file that carries both a setting's alias and its canonical key (e.g.
``max_decs`` and ``maxdecs``) is ambiguous and raises ``ValueError`` naming
both, rather than picking one silently.
"""

import json
import logging
import re
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

# The bundled reference source, read to discover every keyword the reference
# binary's parameter parser accepts (its own `case('...')` arms), so this
# module's "recognized keyword" set cannot drift from the binary being
# targeted. See `_fortran_accepted_keys`.
_DEFAULT_SOURCE = Path(__file__).resolve().parent / "amica15.f90"

# ---------------------------------------------------------------------------
# Value types, read off each `case('key')` arm's `read(tmparg, '(fmt)')` in
# amica15.f90's get_cmd_args (~lines 3100-3700): '(i12)' + a `k == 1` branch
# is a boolean flag, plain '(i12)' is an integer, '(f15.12)'/'(e15.3)' is a
# float, '(a)' is a bare string, and `files`/`field_dim`/`num_samples` are
# whitespace-separated per-file lists.
# ---------------------------------------------------------------------------

_BOOL_KEYS = frozenset(
    {
        "use_grad_norm",
        "use_min_dll",
        "do_newton",
        "do_rho",
        "load_rho",
        "dble_data",
        "load_rej",
        "print_debug",
        "update_A",
        "load_A",
        "update_c",
        "load_c",
        "share_comps",
        "load_comp_list",
        "do_mean",
        "do_sphere",
        "do_approx_sphere",
        "load_all_param",
        "load_sphere",
        "load_mean",
        "update_mu",
        "load_mu",
        "update_beta",
        "load_beta",
        "update_alpha",
        "load_alpha",
        "update_gm",
        "load_gm",
        "write_nd",
        "write_LLt",
        "do_reject",
        "do_history",
        "do_opt_block",
        "fix_init",
        "doscaling",
    }
)

_FLOAT_KEYS = frozenset(
    {
        "min_grad_norm",
        "min_dll",
        "comp_thresh",
        "pcadb",
        "invsigmax",
        "invsigmin",
        "mineig",
        "lrate",
        "minlrate",
        "lratefact",
        "rholrate",
        "newtrate",
        "rholratefact",
        "rho0",
        "minrho",
        "maxrho",
        "rejsig",
    }
)

_STR_KEYS = frozenset({"outdir", "indir"})

_LIST_KEYS = frozenset({"files", "field_dim", "num_samples"})

# Every other keyword the parser accepts (`num_samples`/`data_dim`/... down to
# `seed`) reads as a plain integer; see `_coerce_value`.

# ---------------------------------------------------------------------------
# Fortran keyword -> pamica constructor/fit() key. Identity unless noted
# otherwise in the module docstring's rename table.
# ---------------------------------------------------------------------------

FORTRAN_TO_PAMICA_KEY: dict = {
    # Data-location metadata: not AMICATorchNG constructor kwargs, but carried
    # through unchanged since a caller needs them to load the same data
    # (matches `sample_params.json`'s own `files`/`outdir`/`data_dim`/
    # `field_dim`; `indir`/`num_samples` have no JSON-schema precedent but are
    # equally metadata-only, so they pass through the same way).
    "files": "files",
    "outdir": "outdir",
    "indir": "indir",
    "data_dim": "data_dim",
    "field_dim": "field_dim",
    "num_samples": "num_samples",
    "num_comps": "num_comps",
    # Model size / run length.
    "num_models": "num_models",
    "num_mix_comps": "num_mix",
    "num_mix": "num_mix",
    "max_iter": "max_iter",
    # Preprocessing.
    "do_mean": "do_mean",
    "do_sphere": "do_sphere",
    "do_approx_sphere": "do_approx_sphere",
    "pcakeep": "pcakeep",
    "pcadb": "pcadb",
    "mineig": "mineig",
    # Learning rate / convergence stops (issue #207: use_min_dll/min_dll and
    # use_grad_norm/min_nd are the two independent per-iteration stops;
    # maxdecs is the lrate-decrease-count stop). min_grad_norm -> min_nd and
    # max_decs -> maxdecs are renamed to match AMICATorchNG's constructor
    # spelling (see the module docstring's rename table).
    "lrate": "lrate",
    "minlrate": "minlrate",
    "lratefact": "lratefact",
    "use_min_dll": "use_min_dll",
    "min_dll": "min_dll",
    "use_grad_norm": "use_grad_norm",
    "min_grad_norm": "min_nd",
    "max_decs": "maxdecs",
    "block_size": "block_size",
    # Block-size search (issue #232). Identity mappings: pamica implements
    # Fortran's do_opt_block sweep under Fortran's own four names, with the same
    # arithmetic blk_min/blk_max/blk_step stepping, so a param file means the
    # same thing on both sides. pamica's *defaults* for the three bounds differ
    # (Fortran's 128-1024 sits far below where any pamica backend peaks), but a
    # file that sets them explicitly is honored as written.
    "do_opt_block": "do_opt_block",
    "blk_min": "blk_min",
    "blk_max": "blk_max",
    "blk_step": "blk_step",
    # Newton preconditioner.
    "do_newton": "do_newton",
    "newt_start": "newt_start",
    "newt_ramp": "newt_ramp",
    "newtrate": "newtrate",
    # Outlier rejection.
    "do_reject": "do_reject",
    "rejsig": "rejsig",
    "rejstart": "rejstart",
    "rejint": "rejint",
    "numrej": "maxrej",
    # GG shape (rho) adaptation.
    "rho0": "rho0",
    "minrho": "minrho",
    "maxrho": "maxrho",
    "rholrate": "rholrate",
    "rholratefact": "rholratefact",
    # Source-density family / kurtosis switch schedule.
    "pdftype": "pdftype",
    "kurt_start": "kurt_start",
    "num_kurt": "num_kurt",
    "kurt_int": "kurt_int",
    # Component sharing (multi-model). share_iter is identity: it already
    # matches AMICATorchNG's constructor spelling (sample_params.json's own
    # "share_int" spelling does not -- see the module docstring).
    "share_comps": "share_comps",
    "comp_thresh": "comp_thresh",
    "share_start": "share_start",
    "share_iter": "share_iter",
    # Scaling / mixing-matrix bounds.
    "doscaling": "doscaling",
    "scalestep": "scalestep",
    "invsigmax": "invsigmax",
    "invsigmin": "invsigmin",
    # Reproducibility and the deterministic start (issue #312).
    "seed": "seed",
    "fix_init": "fix_init",
    # Periodic on-disk output: writestep on every array backend, the
    # do_history snapshots on NumPy only (see the module docstring).
    "writestep": "writestep",
    "do_history": "do_history",
    "histstep": "histstep",
}

_USE_INIT_STATE = "reads a prior run's files; pass a saved state to fit(init_state=...)"

# ---------------------------------------------------------------------------
# Every other keyword the reference parser accepts: DELIBERATELY unmapped, not
# missed. Each value is the reason, which names the pamica counterpart if there
# is one that a parameter file cannot express. `read_fortran_param_file` warns
# about these by name rather than dropping them in silence.
# ---------------------------------------------------------------------------

FORTRAN_UNSUPPORTED_KEYS: dict = {
    # Raw-data I/O format: pamica's loaders take an already-typed array/dtype
    # from the caller instead of reading these from the param file.
    "dble_data": "raw-data byte format; pamica infers dtype from the array it is given",
    "byte_size": "raw-data byte width; see dble_data",
    # Pre-filtering pipeline, not ported.
    "filter_length": "FIR pre-filtering pipeline, not ported",
    "dft_length": "DFT pre-filtering pipeline, not ported",
    # Threading: PyTorch manages its own thread pool.
    "max_threads": "Fortran thread-pool size; PyTorch manages its own threading",
    # Warm-start switches: Fortran reads each named parameter from a prior run's
    # output files in ``indir``. pamica warm-starts from a whole saved state
    # passed to fit(init_state=...) instead (issue #312), which a parameter file
    # cannot name; the sphere, mean and rejected samples are always recomputed.
    "load_rho": _USE_INIT_STATE,
    "load_rej": "rejected samples of a prior run; pamica starts rejection afresh",
    "load_A": _USE_INIT_STATE,
    "load_c": _USE_INIT_STATE,
    "load_comp_list": _USE_INIT_STATE,
    "load_all_param": _USE_INIT_STATE,
    "load_sphere": "sphere of a prior run; pamica recomputes it from the data",
    "load_mean": "mean of a prior run; pamica recomputes it from the data",
    "load_mu": _USE_INIT_STATE,
    "load_beta": _USE_INIT_STATE,
    "load_alpha": _USE_INIT_STATE,
    "load_gm": _USE_INIT_STATE,
    # Per-parameter-family EM freeze toggles: Fortran can hold a family fixed
    # during EM. A deliberate exclusion, not a gap (issue #312, recorded in
    # docs/guides/amica-differences.md).
    "update_A": "per-family EM freeze toggle, not exposed",
    "update_c": "per-family EM freeze toggle, not exposed",
    "update_mu": "per-family EM freeze toggle, not exposed",
    "update_beta": "per-family EM freeze toggle, not exposed",
    "update_alpha": "per-family EM freeze toggle, not exposed",
    "update_gm": "per-family EM freeze toggle, not exposed",
    "do_rho": (
        "GG shape (rho) freeze toggle; pamica derives it from pdftype "
        "(dorho = pdftype == 0), not independently settable"
    ),
    # Fortran-side console/output-file reporting: not applicable to the
    # Python API, which returns arrays in memory instead of writing them.
    "print_debug": "Fortran console verbosity, no pamica equivalent",
    "write_nd": "Fortran output-file toggle (weight/gradient dumps)",
    "write_LLt": "Fortran output-file toggle (per-sample log-likelihood dumps)",
    # Misc.
    "decwindow": "decrease-count window size; pamica exposes only max_decs/maxdecs",
}

# ---------------------------------------------------------------------------
# JSON-schema key -> canonical pamica key (issue #304). pamica's own JSON
# schema (sample_params.json, numpy_impl/params.json) spells five settings
# differently from the canonical/constructor name used above: the same three
# Fortran renames (min_grad_norm/max_decs/numrej -> min_nd/maxdecs/maxrej),
# plus num_mix_comps -> num_mix (the JSON schema itself already spells this
# one "num_mix", so the alias only matters for a file that instead uses
# Fortran's "num_mix_comps" spelling), plus share_int -> share_iter, which is
# JSON-schema-only: Fortran's own spelling ("share_iter") already matches the
# canonical name, so it needs no entry in FORTRAN_TO_PAMICA_KEY's rename table.
# Derived from FORTRAN_TO_PAMICA_KEY's own renames (the non-identity entries)
# so the two tables cannot drift apart, plus the one JSON-only addition.
JSON_ALIAS_TO_CANONICAL: dict = {
    key: value for key, value in FORTRAN_TO_PAMICA_KEY.items() if key != value
}
JSON_ALIAS_TO_CANONICAL["share_int"] = "share_iter"

# Canonical pamica key -> the Fortran keyword it came from, for the settings
# FORTRAN_TO_PAMICA_KEY actually renames (the inverse of the non-identity
# entries above). Used by callers that need to go the other way -- write a
# Fortran-format param file from pamica-keyed settings -- so that knowledge
# lives in one place too (see validate_implementations.py's
# write_fortran_param_file).
PAMICA_KEY_TO_FORTRAN_KEY: dict = {
    value: key for key, value in FORTRAN_TO_PAMICA_KEY.items() if key != value
}


def _fortran_accepted_keys(source: Optional[Path] = None) -> Optional[set]:
    """Keywords the reference binary's parameter parser accepts.

    Read from its own ``case('...')`` arms rather than hardcoded, so this
    cannot drift from the bundled binary's source. Returns ``None`` if the
    source is unavailable, which :func:`read_fortran_param_file` treats as
    "translate anything this module has a mapping for and do not warn about
    unrecognized keywords" (mirrors ``validate_implementations.fortran_accepted_keys``).

    ``source`` defaults to the module-level ``_DEFAULT_SOURCE`` looked up at
    call time (not bound as a default argument), so tests can point it at a
    missing path via ``monkeypatch.setattr``.
    """
    if source is None:
        source = _DEFAULT_SOURCE
    if not source.exists():
        return None
    text = source.read_text()
    return set(re.findall(r"^\s*case\('([^']+)'\)", text, re.MULTILINE))


def _coerce_value(key: str, raw: str):
    """Cast one value string to the type its Fortran ``read`` format implies."""
    if key in _LIST_KEYS:
        tokens = raw.split()
        if key == "files":
            return tokens
        try:
            return [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"{key!r} expects integers, got {raw!r}") from exc
    if key in _BOOL_KEYS:
        try:
            flag = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"{key!r} expects an integer 0/1 flag, got {raw!r}"
            ) from exc
        # Fortran's own semantics (amica15.f90: `if (k == 1) then ... .true.`):
        # only exactly 1 is true, so an out-of-range flag (e.g. 2) is false,
        # not an error, matching the reference reader.
        return flag == 1
    if key in _FLOAT_KEYS:
        # Fortran double-precision literals may use 'd'/'D' as the exponent
        # marker instead of 'e'/'E' (e.g. "1.5d-3"); normalize before parsing.
        try:
            return float(raw.replace("D", "e").replace("d", "e"))
        except ValueError as exc:
            raise ValueError(f"{key!r} expects a float, got {raw!r}") from exc
    if key in _STR_KEYS:
        return raw
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key!r} expects an integer, got {raw!r}") from exc


def read_fortran_param_file(path: Union[str, Path]) -> dict:
    """Parse a Fortran ``input.param`` file into pamica constructor/``fit()`` kwargs.

    Reads the literal Fortran text format -- whitespace-separated
    ``key value`` lines, ``#`` full-line comments (Fortran's own comment
    marker; see ``amica15.f90``'s ``get_cmd_args``), blank lines, ints/
    floats/strings, boolean flags as ``0``/``1`` -- and returns a dict keyed
    by pamica's own parameter names (see ``FORTRAN_TO_PAMICA_KEY``), which
    ``AMICA.from_params_file`` (``amica.py``, which auto-detects this format
    and routes through this function) applies the same way it already
    applies a JSON parameter file.

    Unlike the Fortran parser itself, which silently ``cycle``s past a line
    with no value, a malformed line here raises ``ValueError`` -- silently
    dropping a configured setting would contradict this project's no-silent-
    failures policy. A recognized-but-unsupported keyword (see
    ``FORTRAN_UNSUPPORTED_KEYS``) or an unrecognized one is instead a
    ``logger.warning`` naming the keyword, never a silent drop. If a
    non-empty file has content lines but not one keyword is recognized as
    valid Fortran syntax at all (e.g. a JSON file mistakenly handed to this
    reader instead of ``json.load``), that is also a hard ``ValueError``
    rather than a silent all-defaults return; a file of only known-but-
    unsupported keywords is unaffected (it is a real, if useless, param
    file, not a format mismatch).

    Fortran's own comment marker is a line-*leading* ``#`` only; this reader
    is deliberately more permissive (fail-safe direction) and also strips an
    inline ``" #..."`` trailing comment from a value before type coercion.
    Float values additionally accept Fortran's ``d``/``D`` double-precision
    exponent marker (e.g. ``"1.5d-3"``), normalized to ``e`` before
    ``float()``.

    Parameters
    ----------
    path : str or Path
        Path to the Fortran-format parameter file.

    Returns
    -------
    dict
        Parsed settings, keyed by their pamica/JSON name (see
        ``FORTRAN_TO_PAMICA_KEY``). When the same setting is repeated (e.g.
        both ``num_mix_comps`` and ``num_mix``), the last line in the file
        wins, matching the Fortran parser's own sequential overwrite.
    """
    path = Path(path)
    accepted = _fortran_accepted_keys()
    result: dict = {}
    unrecognized: set = set()
    unsupported: set = set()
    content_lines = 0
    recognized_lines = 0

    with path.open("r") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                raise ValueError(
                    f"{path}:{lineno}: malformed line, expected '<key> <value>': "
                    f"{raw_line.rstrip()!r}"
                )
            content_lines += 1
            key, raw_value = parts[0], parts[1].strip()
            # Strip a trailing inline comment before type coercion (deliberately
            # more permissive than Fortran's own line-leading-only `#`).
            hash_idx = raw_value.find(" #")
            if hash_idx != -1:
                raw_value = raw_value[:hash_idx].rstrip()
            if not raw_value:
                raise ValueError(
                    f"{path}:{lineno}: malformed line, expected '<key> <value>': "
                    f"{raw_line.rstrip()!r}"
                )

            if accepted is not None and key not in accepted:
                unrecognized.add(key)
                continue
            recognized_lines += 1

            json_key = FORTRAN_TO_PAMICA_KEY.get(key)
            if json_key is None:
                unsupported.add(key)
                continue

            try:
                result[json_key] = _coerce_value(key, raw_value)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc

    # A file with no content lines at all (empty, or only whitespace and
    # comments) cannot configure anything; returning {} would silently hand
    # the caller an all-defaults run while they believe their param file was
    # applied (silent-failure review of PR #301). Needs no `accepted` check:
    # emptiness is format-independent.
    if content_lines == 0:
        raise ValueError(
            f"{path}: no content lines (the file is empty or holds only "
            "comments/whitespace). Refusing to silently return an "
            "all-defaults result."
        )

    # Only meaningful when `accepted` is known: a file where not a single
    # content line's keyword was recognized as valid Fortran syntax at all is
    # very likely the wrong format entirely (e.g. JSON handed to this reader
    # by mistake), so this is a hard error rather than a silent all-defaults
    # result. A file of only known-but-unsupported keywords (recognized, just
    # not translatable) is a legitimate, if useless, param file and does NOT
    # hit this -- see FORTRAN_UNSUPPORTED_KEYS's warning below instead.
    if accepted is not None and recognized_lines == 0:
        raise ValueError(
            f"{path}: {content_lines} content line(s) but not one keyword was "
            "recognized by the reference Fortran parser -- this usually means "
            "the file is not actually the Fortran input.param text format "
            "(e.g. JSON handed to read_fortran_param_file by mistake). "
            "Refusing to silently return an all-defaults result."
        )

    if unrecognized:
        logger.warning(
            "%s: %d keyword(s) not recognized by the reference Fortran parser "
            "(dropped -- a typo, or a different amica15.f90 revision than the "
            "one bundled with pamica): %s",
            path,
            len(unrecognized),
            sorted(unrecognized),
        )
    if unsupported:
        logger.warning(
            "%s: %d Fortran keyword(s) have no pamica equivalent and are "
            "deliberately dropped (see pamica.fortran_params."
            "FORTRAN_UNSUPPORTED_KEYS and docs/guides/validation.md#parameter-files): %s",
            path,
            len(unsupported),
            sorted(unsupported),
        )
    return result


def _apply_json_aliases(data: dict, path: Union[str, Path]) -> dict:
    """Translate a parsed JSON parameter file's keys to canonical pamica keys.

    See ``JSON_ALIAS_TO_CANONICAL``. A key that carries both an alias and its
    own canonical spelling (e.g. both ``max_decs`` and ``maxdecs``) is
    ambiguous -- which one wins would be an arbitrary silent choice -- so this
    raises rather than picking one. Non-aliased keys (including NumPy-only
    JSON keys like ``kurt_start``) pass through unchanged.
    """
    conflicts = sorted(
        (alias, canonical)
        for alias, canonical in JSON_ALIAS_TO_CANONICAL.items()
        if alias in data and canonical in data
    )
    if conflicts:
        names = ", ".join(f"{alias!r}/{canonical!r}" for alias, canonical in conflicts)
        raise ValueError(
            f"{path}: JSON parameter file has both an alias and its canonical "
            f"key for the same setting ({names}); keep only one."
        )
    return {JSON_ALIAS_TO_CANONICAL.get(k, k): v for k, v in data.items()}


def read_params_file(path: Union[str, Path]) -> dict:
    """Parse a pamica parameter file into canonical pamica keys (issue #304).

    The single params-file entry point every backend should use: content-sniffs
    the format (JSON if the file's first non-whitespace character is ``{`` or
    ``[``, otherwise the literal Fortran ``input.param`` text format via
    :func:`read_fortran_param_file`), rather than trusting the file extension,
    and returns the same canonical pamica keys either way.

    A JSON top level must be an object (a JSON array has no keys to
    translate); a JSON file's own keys pass through ``JSON_ALIAS_TO_CANONICAL``
    (see the module docstring), and a file that sets both an alias and its
    canonical key for the same setting raises ``ValueError``. Malformed JSON
    raises ``json.JSONDecodeError`` (a ``ValueError`` subclass). The Fortran
    branch's own error/warning behavior (malformed lines, unrecognized/
    unsupported keywords, an effectively-empty file) is documented on
    :func:`read_fortran_param_file`.

    Parameters
    ----------
    path : str or Path
        Path to a JSON or Fortran-format parameter file.

    Returns
    -------
    dict
        Parsed settings, keyed by pamica's canonical names (see
        ``FORTRAN_TO_PAMICA_KEY``).
    """
    path = Path(path)
    text = path.read_text()
    if text.lstrip()[:1] in ("{", "["):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(
                f"{path}: JSON parameter file's top level must be an object, "
                f"got {type(data).__name__}"
            )
        return _apply_json_aliases(data, path)
    return read_fortran_param_file(path)
