"""Spread of the per-iteration cost by backend and ``block_size`` (issue #361).

The minimum over three back-to-back repeats moved by up to 1.7x between two
sweeps for PyTorch on the Apple GPU, enough to change its order against the CPU.
Here the backends take turns within each round, so a change in the machine's
state reaches all of them, and every round is kept. Bundled 32-channel sample,
one model, float32 and float64 on the CPU, each fit warmed by a 5-iteration fit.

``--package ROOT`` times another version of the package (a directory holding its
``pamica/``) with this benchmark and today's software, which separates a change
in pamica from one in macOS, PyTorch or MLX::

    uv run python .context/issue-361/block_size_spread.py OUT.json [--rounds 7]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "benchmarks")]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--blocks", default="512,2048,8192,30504")
    ap.add_argument(
        "--backends", default="mlx-f32,torch-mps-f32,torch-cpu-f32,torch-cpu-f64"
    )
    ap.add_argument("--package", type=Path, help="root of another pamica version")
    args = ap.parse_args()
    if args.package:
        sys.path.insert(0, str(args.package.resolve()))

    import benchmark_dimsweep as bds
    import pamica
    from controlled_precision import load_data, provenance

    if args.package and not Path(pamica.__file__).is_relative_to(
        args.package.resolve()
    ):
        raise RuntimeError(f"imported {pamica.__file__}")
    data, _ = load_data(32, 30504)
    backends = args.backends.split(",")
    rows = []
    for block in (int(b) for b in args.blocks.split(",")):
        bds.BLOCK_SIZE = block
        ms: dict[str, list[float]] = {b: [] for b in backends}
        ll = {}
        for _ in range(args.rounds):
            for b in backends:
                t, ll[b] = bds._run_backend(b, data, args.iters, 1)
                ms[b].append(round(t, 2))
        for b in backends:
            rows.append(
                dict(block_size=block, backend=b, ms_per_iter=ms[b],
                     minimum=min(ms[b]), median=statistics.median(ms[b]),
                     maximum=max(ms[b]), final_ll=ll[b])
            )  # fmt: skip
            print(
                f"block={block:5d} {b:14s} min {min(ms[b]):6.1f}  median "
                f"{statistics.median(ms[b]):6.1f}  max {max(ms[b]):6.1f}",
                flush=True,
            )
    out = dict(
        settings=dict(iters=args.iters, rounds=args.rounds, seed=bds.SEED),
        package=str(args.package) if args.package else "this checkout",
        nice=os.nice(0),
        load_after=os.getloadavg(),
        provenance=provenance(),
        rows=rows,
    )
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
