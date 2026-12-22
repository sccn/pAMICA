"""Markdown tables of ``docs/guides/validation.md`` from this directory's raw
records (issues #209, #361), so the guide's figures are never typed by hand.

    uv run python .context/issue-361/render_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
LABEL = {
    "torch-f32": "PyTorch float32",
    "mlx-f32": "MLX float32",
    "torch-f32-tol0": "PyTorch float32, `float32_ll_tol=0`",
    "mlx-f32-tol0": "MLX float32, `float32_ll_tol=0`",
    "torch-f64": "PyTorch float64",
    "fortran-shared": "Reference, shared start",
    "fortran-own": "Reference, own draw",
    "seeds": "PyTorch float64, two seeds",
}


def sci(x: float) -> str:
    return f"{x:.1e}".replace("e-0", "e-").replace("e+00", "")


def corr(x: float) -> str:
    """A correlation with its distance from 1 to two significant digits."""
    digits = 4
    while digits < 12 and round(1 - x, digits) < 10 ** (1 - digits):
        digits += 1
    return f"{x:.{digits}f}"


def stops(values: list) -> str:
    """``[[iteration, reason], ...]`` with repeats dropped."""
    shown = [f"`{r}`, {i}" for i, r in values]
    return "; ".join(dict.fromkeys(shown))


def contrast_table(cs: list[dict], arms: tuple[str, ...], first: str) -> None:
    print(f"| {first} | k | Data | Stop, both arms | Largest LL difference | Mean correlation "
          "| Lowest component | Components below 0.95 | Largest Amari distance |")  # fmt: skip
    print("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for arm in arms:
        groups: dict = {}
        for c in cs:
            if c.get("arm", "seeds") == arm:
                groups.setdefault((c["channels"], c["frames"]), []).append(c)
        for (nc, n), g in sorted(groups.items(), key=lambda kv: -kv[1][0]["k"]):
            ends = [c["a_stop"] for c in g] + [c["b_stop"] for c in g]
            print(
                f"| {LABEL[arm]} | {g[0]['k']:.0f} | {nc} ch, {n} fr | {stops(ends)} | "
                f"{sci(max(abs(c['ll_difference']) for c in g))} | "
                f"{corr(sum(c['mean_corr'] for c in g) / len(g))} | "
                f"{corr(min(c['min_corr'] for c in g))} | "
                f"{sum(c['components_below_0_95'] for c in g)} of {nc * len(g)} | "
                f"{sci(max(c['amari'] for c in g))} |"
            )


TIMED = {
    "mlx-f32": "MLX f32",
    "torch-mps-f32": "torch-MPS f32",
    "torch-cpu-f32": "torch-CPU f32",
    "torch-cpu-f64": "torch-CPU f64",
    "numpy-cpu-f64": "NumPy f64",
}


def timing_tables() -> None:
    """The lower of the two sweeps' minima per cell, and the first sweep's LL."""
    sweeps = [
        json.loads(p.read_text()) for p in sorted(RAW.glob("backend_timing*.json"))
    ]
    timing = sweeps[0]
    for row, *others in zip(*(s["rows"] for s in sweeps), strict=True):
        same = ("sweep", "backend", "channels", "block_size", "n_models", "final_ll")
        assert all(o[k] == row[k] for o in others for k in same), row
        row["ms_per_iter"] = min(r["ms_per_iter"] for r in (row, *others))
    print(f"\n## Timing: best of {len(sweeps)} sweeps")
    for sweep, key in (("channels", "channels"), ("blocks", "block_size"),
                       ("models", "block_size")):  # fmt: skip
        rows = [r for r in timing["rows"] if r["sweep"] == sweep]
        arms = [b for b in TIMED if any(r["backend"] == b for r in rows)]
        for field, form in (("ms_per_iter", "{:.1f}"), ("final_ll", "{:.6f}")):
            print(f"\n{sweep}: {field}\n")
            print(f"| {key} | " + " | ".join(TIMED[b] for b in arms) + " |")
            print("|---:" * (len(arms) + 1) + "|")
            for value in dict.fromkeys(r[key] for r in rows):
                by = {r["backend"]: r[field] for r in rows if r[key] == value}
                cells = " | ".join(form.format(by[b]) for b in arms)
                print(f"| {value} | {cells} |")


def spread_table() -> None:
    for name in ("block_size_spread", "block_size_spread_df6b3ad"):
        path = RAW / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())["rows"]
        arms = [b for b in TIMED if any(r["backend"] == b for r in rows)]
        print(f"\n## {name}: median (range) in ms per iteration\n")
        print("| `block_size` | " + " | ".join(TIMED[b] for b in arms) + " |")
        print("|---:" * (len(arms) + 1) + "|")
        for block in dict.fromkeys(r["block_size"] for r in rows):
            by = {r["backend"]: r for r in rows if r["block_size"] == block}
            print(f"| {block} | " + " | ".join(
                f"{by[b]['median']:.1f} ({by[b]['minimum']:.1f} to {by[b]['maximum']:.1f})"
                for b in arms) + " |")  # fmt: skip


def main() -> None:
    timing_tables()
    spread_table()
    if not (RAW / "controlled_contrasts.json").exists():
        return
    data = json.loads((RAW / "controlled_contrasts.json").read_text())
    fits = json.loads((RAW / "controlled_fits.json").read_text())

    def pick(kind: str, **want) -> list[dict]:
        return [c for c in data[kind] if all(c[k] == v for k, v in want.items())]

    base = dict(mode="matched", newton=False)
    for budget in (2000, 6000):
        print(f"\n## Precision, matched {budget}, Newton off")
        contrast_table(
            pick("precision", max_iter=budget, **base), ("torch-f32", "mlx-f32"), "Arm"
        )
        print(f"\n## Implementation, matched {budget}, Newton off")
        contrast_table(
            pick("implementation", max_iter=budget, **base),
            ("fortran-shared", "fortran-own"), "Arm",
        )  # fmt: skip
    print("\n## Start-to-start scale, matched 2000, Newton off")
    contrast_table(pick("start", max_iter=2000, **base), ("seeds",), "Arm")
    print("\n## Newton on, matched 2000")
    on = dict(mode="matched", newton=True)
    contrast_table(pick("precision", **on), ("torch-f32", "mlx-f32"), "Arm")
    contrast_table(pick("implementation", **on), ("fortran-shared",), "Arm")

    print("\n## Default stops: where each arm ends (seeds 42, 7, 13)")
    for newton in (False, True):
        print(f"\nNewton {'on' if newton else 'off'}")
        rows: dict = {}
        for f in fits:
            if f["mode"] == "default" and f["newton"] is newton:
                rows.setdefault((-f["k"], f["channels"], f["frames"]), {}).setdefault(
                    f["arm"], []
                ).append([f["stop_iteration"], f["stop_reason"]])
        arms = ("torch-f64", "fortran-shared", "torch-f32", "mlx-f32",
                "torch-f32-tol0", "mlx-f32-tol0")  # fmt: skip
        print("| k | Data | " + " | ".join(LABEL[a] for a in arms) + " |")
        print("|---:|---" + "|---" * len(arms) + "|")
        for (k, nc, n), by in sorted(rows.items()):
            cells = " | ".join(stops(by[a]) if a in by else "" for a in arms)
            print(f"| {-k:.0f} | {nc} ch, {n} fr | {cells} |")
    print("\n## Default stops: distance from the float64 fit with the same stops")
    for kind in ("precision", "float32_ll_tol"):
        cs = pick(kind, mode="default")
        for newton in (False, True):
            sub = [c for c in cs if c["newton"] is newton]
            if sub:
                print(f"\n{kind}, Newton {'on' if newton else 'off'}")
                contrast_table(sub, tuple(dict.fromkeys(c["arm"] for c in sub)), "Arm")


if __name__ == "__main__":
    main()
