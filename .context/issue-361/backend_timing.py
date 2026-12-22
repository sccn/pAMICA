"""Per-iteration cost and log-likelihood of every Apple Silicon backend on the
bundled sample EEG (issue #361).

Uses the adapters of ``benchmarks/benchmark_dimsweep.py`` (warmed, minimum over
repeats, Newton off, seed 42) with its block size set per run, on:

* ``channels``: 8, 16, 24 and 32 channels at ``block_size`` 8192, one model;
* ``blocks``: ``block_size`` 512, 2048, 8192 and 30504 at 32 channels, one model;
* ``models``: two models at 32 channels, ``block_size`` 512 and 8192.

Timings need an idle machine and the Apple GPU to themselves::

    uv run python .context/issue-361/backend_timing.py [--iters 40] [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "benchmarks")]

import benchmark_dimsweep as bds  # noqa: E402
from controlled_precision import load_data, provenance  # noqa: E402

FRAMES = 30504
GPU_AND_CPU = ("mlx-f32", "torch-mps-f32", "torch-cpu-f32", "torch-cpu-f64")
ALL = (*GPU_AND_CPU, "numpy-cpu-f64")
# (sweep, channels, block size, models, backends)
RUNS = [
    *[("channels", nc, 8192, 1, ALL) for nc in (8, 16, 24, 32)],
    *[("blocks", 32, b, 1, GPU_AND_CPU) for b in (512, 2048, 8192, FRAMES)],
    *[("models", 32, b, 2, ALL) for b in (512, 8192)],
]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=HERE / "raw" / "backend_timing.json")
    args = ap.parse_args()
    rows, start = [], time.perf_counter()
    load_before = os.getloadavg()
    for sweep, nc, block, models, backends in RUNS:
        data, _ = load_data(nc, FRAMES)
        bds.BLOCK_SIZE = block
        for backend in backends:
            ms, ll = bds._run_backend(
                backend, data, args.iters, args.repeats, n_models=models
            )
            rows.append(
                dict(sweep=sweep, backend=backend, channels=nc, block_size=block,
                     n_models=models, ms_per_iter=round(ms, 2), final_ll=ll,
                     load_1min=round(os.getloadavg()[0], 1))
            )  # fmt: skip
            print(
                f"{sweep:8s} {nc:2d}ch block={block:5d} models={models} "
                f"{backend:14s} {ms:8.1f} ms/it  LL={ll:.8f}",
                flush=True,
            )
    out = dict(
        settings=dict(iters=args.iters, repeats=args.repeats, frames=FRAMES,
                      seed=bds.SEED, n_mix=bds.N_MIX, do_newton=False),
        load_before=load_before, load_after=os.getloadavg(),
        wall_s=round(time.perf_counter() - start, 1),
        platform=bds._platform_info(), provenance=provenance(), rows=rows,
    )  # fmt: skip
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
