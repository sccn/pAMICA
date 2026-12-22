"""The bundled single-model tier of ``benchmarks/reproduce_table1.py`` with its
seeded reference runs (issues #360, #361).

Since issue #360 the tier gives the reference the same seed number as pamica
(301-305), where the runs quoted before drew clock-based seeds. The pamica fits
are deterministic, so their matrices come from issue #351's record of the same
protocol, and ``refit`` checks one of them bit for bit against today's code.
Each step is a separate process, so the runs can go in parallel::

    S=.context/issue-361/table1_seeded.py
    uv run python $S reference WORK SEED     # one per seed, one thread
    uv run python $S refit WORK SEED
    uv run python $S compare WORK
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from controlled_precision import REFERENCE_VERSION, provenance  # noqa: E402

BASINS = HERE.parent / "issue-351"
SEEDS = (301, 302, 303, 304, 305)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    step, work = sys.argv[1], Path(sys.argv[2])
    basins = _load(BASINS / "bundled_single_basins.py", "basins_351")
    t1 = basins._table1()
    saved = np.load(BASINS / "raw/bundled_basins/bundled_single_basins.npz")
    pamica = {
        int(str(n).removeprefix("pamica_seed")): (saved["W"][i], float(saved["ll"][i]))
        for i, n in enumerate(saved["names"])
        if str(n).startswith("pamica_seed")
    }
    if step == "reference":
        from pamica import AMICANative

        seed = int(sys.argv[3])
        data, _ = t1.load_bundled_data()
        binary = t1.resolve_binary(None, REFERENCE_VERSION)
        eng = AMICANative(binary=binary, **basins.fortran_kwargs(t1, seed, 1)).fit(data)
        assert eng.output_ is not None
        LL = np.asarray(eng.output_.LL)
        np.savez(work / f"table1_ref{seed}.npz", W=eng.output_.W[:, :, 0], LL=LL)
        print(f"reference seed {seed}: LL={LL[-1]:.6f} after {(LL != 0).sum()}")
    elif step == "refit":
        # The script's own pamica call, without its reference runs.
        seed = int(sys.argv[3])
        sys.argv = [
            "",
            str(work / f"refit{seed}.npz"),
            "0",
            "--pamica-seeds",
            str(seed),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            basins.main()
        W = np.load(work / f"refit{seed}.npz")["W"][0]
        rec = dict(
            seed=seed,
            bit_identical=bool(np.array_equal(W, pamica[seed][0])),
            max_abs_difference=float(np.abs(W - pamica[seed][0]).max()),
        )
        (work / f"refit{seed}_check.json").write_text(json.dumps(rec))
        print(rec)
    else:
        ref = {s: np.load(work / f"table1_ref{s}.npz") for s in SEEDS}

        def pair(a: np.ndarray, b: np.ndarray) -> dict:
            c = t1.xcorr(a, b)
            return dict(mean_corr=float(c.mean()), min_corr=float(c.min()),
                        amari=float(t1.amari_distance(a, b)))  # fmt: skip

        def summary(ps: list[dict]) -> dict:
            return dict(
                n=len(ps),
                mean_corr=float(np.mean([p["mean_corr"] for p in ps])),
                min_corr=min(p["min_corr"] for p in ps),
                mean_amari=float(np.mean([p["amari"] for p in ps])),
                max_amari=max(p["amari"] for p in ps),
            )

        per_seed = {
            s: dict(reference_ll=float(ref[s]["LL"][-1]), pamica_ll=pamica[s][1],
                    **pair(ref[s]["W"], pamica[s][0]))
            for s in SEEDS
        }  # fmt: skip
        out = dict(
            per_seed=per_seed,
            five_pairs=summary(list(per_seed.values())),
            all_pairs=summary(
                [pair(ref[a]["W"], pamica[b][0]) for a in SEEDS for b in SEEDS]
            ),
            reference_vs_reference=summary(
                [pair(ref[a]["W"], ref[b]["W"])
                 for a, b in itertools.combinations(SEEDS, 2)]
            ),
            pamica_refit=[
                json.loads(p.read_text()) for p in sorted(work.glob("refit*_check.json"))
            ],
            reference_threads=1,
            reference_version=REFERENCE_VERSION,
            provenance=provenance(),
        )  # fmt: skip
        path = HERE / "raw" / "table1_seeded_single.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
