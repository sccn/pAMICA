"""Controlled precision and implementation contrasts (issues #209, #361).

The k = 152 rows this replaces compared a float32 fit that had stopped at
iteration 1735 with float64 fits of 2000 iterations. Here every fit is a
separate task with its settings, stop iteration and stop reason recorded, and
only fits that differ in one variable are compared:

* precision: ``AMICATorchNG`` on the CPU, float32 against float64, and MLX
  float32 against that float64 fit. A seed gives every array backend the same
  start (rounded to float32 where the fit is float32).
* implementation: the reference binary against ``AMICATorchNG``, both float64,
  from pamica's initial state (``pamica.native.seed_state``) and from the
  binary's own draw for the same seed number.

``matched`` fits have every stopping rule off and return their last iterate, so
all arms run the same number of iterations. ``default`` fits keep pamica's
default stops, which records when each arm would have stopped by itself (every
seed on the full sample, one seed at the other k); the ``tol0`` arms repeat them
with ``float32_ll_tol=0``, the rule before issue #362.

Data: the bundled sample EEG (32 channels, 30504 frames). k = frames /
channels**2 is swept over channel subsets spread over the scalp (all frames)
and over leading frames (all channels).

Workers claim fits from a work directory, so several can run at once and an
interrupted sweep resumes. MLX fits need the Apple GPU to themselves::

    P=.context/issue-361/controlled_precision.py
    uv run python $P run --group torch --work WORK --threads 4   # twice
    uv run python $P run --group fortran --work WORK             # three times
    uv run python $P run --group mlx --work WORK
    uv run python $P collect --work WORK
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SAMPLE = REPO / "pamica" / "sample_data"
REFERENCE_VERSION = "v0.3.3"

# (channels, frames), in the order of the tables: channels at all 30504 frames,
# then frames at all 32 channels.
CONFIGS = [(8, 30504), (16, 30504), (24, 30504), (32, 30504), (32, 20480), (32, 10240)]
FULL = (32, 30504)
SEEDS = (42, 7, 13)
BUDGET, LONG_BUDGET = 2000, 6000
BLOCK_SIZE = 8192
# Every stop off. A negative floor cannot be reached: lrate and the gradient
# norm are never negative, and a float32 lrate can underflow to exactly 0.
NO_STOPS = dict(use_min_dll=False, use_grad_norm=False, minlrate=-1.0, min_nd=-1.0)
GROUPS = {
    "torch": ("torch-f64", "torch-f32", "torch-f32-tol0"),
    "mlx": ("mlx-f32", "mlx-f32-tol0"),
    "fortran": ("fortran-shared", "fortran-own"),
}


def tasks(group: str) -> list[dict]:
    """The fits of one group, longest first."""
    out = []
    for arm in GROUPS[group]:
        tol0 = arm.endswith("tol0")
        for nc, n in CONFIGS:
            for seed in SEEDS:
                base = dict(arm=arm, channels=nc, frames=n, seed=seed, newton=False)
                if not tol0:
                    out.append(dict(base, mode="matched", max_iter=BUDGET))
                    if seed == SEEDS[0] and arm != "fortran-own":
                        out.append(dict(base, mode="matched", max_iter=LONG_BUDGET))
                if arm != "fortran-own" and ((nc, n) == FULL or seed == SEEDS[0]):
                    out.append(dict(base, mode="default", max_iter=BUDGET))
                if (nc, n) == FULL and arm != "fortran-own":
                    newton = dict(base, newton=True, max_iter=BUDGET)
                    if not tol0:
                        out.append(dict(newton, mode="matched"))
                    out.append(dict(newton, mode="default"))
    return sorted(out, key=lambda t: -t["max_iter"] * t["channels"] * t["frames"])


def task_id(t: dict) -> str:
    return (
        f"{t['arm']}_c{t['channels']}_n{t['frames']}_s{t['seed']}"
        f"_{t['mode']}{t['max_iter']}_newton{int(t['newton'])}"
    )


def load_data(nc: int, n: int) -> tuple[np.ndarray, list[int]]:
    """The first ``n`` frames of ``nc`` channels spread over the scalp
    (farthest-point selection on the sample's own electrode positions)."""
    import scipy.io

    from pamica.torch_impl.utils import load_eeglab_data

    sys.path.insert(0, str(REPO / "benchmarks"))
    from channel_selection import select_distributed_channels

    full = load_eeglab_data(
        str(SAMPLE / "eeglab_data.fdt"), data_dim=32, field_dim=30504
    ).astype(np.float64)
    eeg = scipy.io.loadmat(
        SAMPLE / "eeglab_data.set", squeeze_me=True, struct_as_record=False
    )["EEG"]
    pos = np.array([[c.X, c.Y, c.Z] for c in eeg.chanlocs], dtype=float)
    sel = select_distributed_channels(pos, nc)
    if len(sel) != nc:
        raise RuntimeError(f"{len(sel)} localized channels, needed {nc}")
    return np.ascontiguousarray(full[sel, :n]), [int(i) for i in sel]


def torch_model(t: dict, dtype: str, **kw):
    import torch

    from pamica.torch_impl import AMICATorchNG

    return AMICATorchNG(
        n_channels=t["channels"],
        n_models=1,
        n_mix=3,
        block_size=BLOCK_SIZE,
        do_newton=t["newton"],
        seed=t["seed"],
        device="cpu",
        dtype=getattr(torch, dtype),
        **kw,
    )


def ll_in_float64(t: dict, X: np.ndarray, p: dict) -> float:
    """The log-likelihood of fitted parameters ``p``, evaluated in float64, so
    every arm's solution is scored by the same arithmetic."""
    import torch

    ev = torch_model(t, "float64")
    ev._preprocess(X)
    ev._initialize_parameters()
    for name, value in p.items():
        cur = getattr(ev, name)
        new = torch.as_tensor(np.asarray(value, dtype=np.float64))
        if new.shape != cur.shape:
            raise RuntimeError(f"{name}: {tuple(new.shape)} != {tuple(cur.shape)}")
        setattr(ev, name, new)
    ev._update_unmixing_matrices()
    lht = ev._model_loglik_unchecked(X)
    return float(lht.sum(axis=0).mean() / t["channels"])


def fit_array_backend(t: dict, X: np.ndarray) -> dict:
    kw: dict = {}
    if t["mode"] == "matched":
        kw.update(NO_STOPS, keep_best=False)
    if t["arm"].endswith("tol0"):
        kw["float32_ll_tol"] = 0.0
    if t["arm"].startswith("torch"):
        dtype = "float64" if "f64" in t["arm"] else "float32"
        m = torch_model(t, dtype, **kw)
        conv = lambda v: v.detach().cpu().numpy()  # noqa: E731
    else:
        from pamica.mlx_impl import AMICAMLXNG

        m = AMICAMLXNG(
            n_channels=t["channels"], n_models=1, n_mix=3, block_size=BLOCK_SIZE,
            do_newton=t["newton"], seed=t["seed"], **kw,
        )  # fmt: skip
        conv = np.array
    t0 = time.perf_counter()
    m.fit(X, max_iter=t["max_iter"], verbose=False)
    wall = time.perf_counter() - t0
    hist = np.asarray(m.ll_history, dtype=float)
    params = {k: conv(getattr(m, k)) for k in ("A", "mu", "beta", "alpha", "rho")}
    return dict(
        stop_iteration=int(hist.size),
        stop_reason=m.stop_reason,
        final_ll=float(m.final_ll_),
        last_iteration_ll=float(hist[-1]),
        ll_float64=ll_in_float64(t, X, params),
        ll_history=hist,
        ll_decreases=int((np.diff(hist) < 0).sum()),
        final_lrate=float(m.lrate),
        W=np.linalg.inv(params["A"].astype(np.float64).T),  # rows are components
        wall_s=wall,
    )


# amica15.f90:1054-1097. One message covers both floor conditions (:1058).
STOPS = [
    ("Got NaN", "nan_ll"),
    ("likelihood increasing by less than", "min_dll"),
    ("norm of weight gradient less than", "grad_norm"),
    ("minimum change threshold met", "lrate_or_gradnorm_floor"),
]


def fit_fortran(t: dict, X: np.ndarray) -> dict:
    from pamica.native import resolver
    from pamica.native.engine import AMICANative, _render_param
    from pamica.native.seed_state import seed_from_torch, write_seed_files

    exe = resolver.resolve(REFERENCE_VERSION)
    nc, n = X.shape
    settings: dict = dict(
        num_models=1, num_mix_comps=3, pdftype=0, max_iter=t["max_iter"],
        block_size=BLOCK_SIZE, do_newton=int(t["newton"]), seed=t["seed"],
        write_LLt=0, writestep=t["max_iter"] + 1,
    )  # fmt: skip
    if t["mode"] == "matched":
        settings.update(use_min_dll=0, use_grad_norm=0, minlrate=-1.0, min_grad_norm=0)
    with tempfile.TemporaryDirectory(prefix="w33_ref_") as td:
        work = Path(td)
        if t["arm"] == "fortran-shared":
            init = torch_model(t, "float64")
            init._preprocess(X)
            init._initialize_parameters()
            (work / "init").mkdir()
            settings["indir"] = "./init"
            settings.update(write_seed_files(seed_from_torch(init), work / "init"))
        param = AMICANative(threads=1)._input_params(nc, n, settings)
        X.astype("<f4").ravel(order="F").tofile(work / "data.fdt")
        (work / "amicaout").mkdir()
        (work / "input.param").write_text(_render_param(param))
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(exe), "input.param"], cwd=work, capture_output=True, text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )  # fmt: skip
        wall = time.perf_counter() - t0
        out = work / "amicaout"
        if proc.returncode != 0 or "Reinitiali" in proc.stdout:
            raise RuntimeError(f"exit {proc.returncode}: {proc.stdout[-1500:]}")
        text = proc.stdout + (out / "out.txt").read_text(errors="replace")

        def read(name: str, shape: tuple) -> np.ndarray:
            raw = np.fromfile(out / name, dtype="<f8")
            return raw[: int(np.prod(shape))].reshape(shape, order="F")

        LL = read("LL", (t["max_iter"],))
        A = read("A", (nc, nc)).T  # component rows, as pamica stores them
        params = dict(A=A, mu=read("mu", (3, nc)), beta=read("sbeta", (3, nc)),
                      alpha=read("alpha", (3, nc)), rho=read("rho", (3, nc)))  # fmt: skip
    hist = LL[LL != 0.0]
    if not hist.size or not np.isfinite(hist).all():
        raise RuntimeError("degenerate reference run")
    return dict(
        stop_iteration=int(hist.size),
        stop_reason=next((r for s, r in STOPS if s in text), "max_iter"),
        final_ll=float(hist[-1]),
        last_iteration_ll=float(hist[-1]),
        ll_float64=ll_in_float64(t, X, params),
        ll_history=hist,
        ll_decreases=int((np.diff(hist) < 0).sum()),
        reference_params={k: str(v) for k, v in param.items()},
        reference_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        W=np.linalg.inv(A.T),
        wall_s=wall,
    )


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def provenance() -> dict:
    import torch

    info = dict(
        commit=git("rev-parse", "HEAD"),
        package_tree=git("rev-parse", "HEAD:pamica"),
        package_modified=bool(git("status", "--porcelain", "--", "pamica")),
        host=f"{platform.system()} {platform.release()} {platform.machine()}",
        torch=torch.__version__,
        numpy=np.__version__,
        torch_threads=torch.get_num_threads(),
    )
    try:
        from importlib.metadata import version

        info["mlx"] = version("mlx")
    except Exception:  # noqa: BLE001 (MLX is optional)
        info["mlx"] = None
    return info


def run(args: argparse.Namespace) -> int:
    import torch

    torch.set_num_threads(args.threads)
    args.work.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    failures = 0
    for t in tasks(args.group):
        tid = task_id(t)
        if args.only and args.only not in tid:
            continue
        try:  # one worker per fit
            os.close(os.open(args.work / f"{tid}.claim", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            X, channels = load_data(t["channels"], t["frames"])
            fit = fit_fortran if args.group == "fortran" else fit_array_backend
            r = fit(t, X)
        except Exception:  # noqa: BLE001 (reported; the sweep goes on)
            failures += 1
            (args.work / f"{tid}.claim").unlink()
            print(f"FAILED {tid}\n{traceback.format_exc()}", flush=True)
            continue
        np.savez(args.work / f"{tid}.npz", W=r.pop("W"), ll_history=r.pop("ll_history"))
        row = dict(id=tid, **t, k=t["frames"] / t["channels"] ** 2,
                   block_size=BLOCK_SIZE, channel_indices=channels, **r,
                   provenance=prov)  # fmt: skip
        (args.work / f"{tid}.json").write_text(json.dumps(row, indent=1))
        print(
            f"{tid}: {row['stop_reason']}@{row['stop_iteration']} "
            f"LL={row['final_ll']:.8f} ({row['wall_s']:.0f}s)",
            flush=True,
        )
    return 1 if failures else 0


def contrast(a: dict, b: dict, W: dict, H: dict) -> dict:
    """``b`` against ``a``: log-likelihood difference and matched components."""
    from pamica.validate import amari_distance, compare_results

    Wa, Wb = W[a["id"]], W[b["id"]]
    c = compare_results(
        {"final_ll": a["final_ll"], "W": Wa, "final_iter": a["stop_iteration"]},
        {"final_ll": b["final_ll"], "W": Wb, "final_iter": b["stop_iteration"]},
    )
    corr = np.asarray(c["component_correlations"])
    return dict(
        a=a["id"], b=b["id"], channels=a["channels"], frames=a["frames"], k=a["k"],
        seed_a=a["seed"], seed_b=b["seed"], newton=a["newton"], mode=a["mode"],
        max_iter=a["max_iter"],
        a_stop=[a["stop_iteration"], a["stop_reason"]],
        b_stop=[b["stop_iteration"], b["stop_reason"]],
        a_final_ll=a["final_ll"], b_final_ll=b["final_ll"],
        ll_difference=b["final_ll"] - a["final_ll"],
        ll_float64_difference=b["ll_float64"] - a["ll_float64"],
        first_iteration_ll_difference=float(H[b["id"]][0] - H[a["id"]][0]),
        mean_corr=float(corr.mean()), min_corr=float(corr.min()),
        components_below_0_95=int((corr < 0.95).sum()),
        amari=float(amari_distance(Wa, Wb)),
    )  # fmt: skip


def collect(args: argparse.Namespace) -> int:
    rows, W, H, missing = [], {}, {}, []
    for t in [t for g in GROUPS for t in tasks(g)]:
        path = args.work / f"{task_id(t)}.json"
        if not path.exists():
            missing.append(task_id(t))
            continue
        rows.append(json.loads(path.read_text()))
        with np.load(path.with_suffix(".npz")) as z:
            W[rows[-1]["id"]], H[rows[-1]["id"]] = z["W"], z["ll_history"]
    if missing:
        print(f"{len(missing)} fits missing, e.g. {missing[:3]}")
        if not args.partial:
            return 1
    by = {r["id"]: r for r in rows}

    def peer(r: dict, **change) -> dict | None:
        keys = ("arm", "channels", "frames", "seed", "mode", "max_iter", "newton")
        return by.get(task_id({**{k: r[k] for k in keys}, **change}))

    contrasts: dict[str, list] = {
        "precision": [], "implementation": [], "start": [], "float32_ll_tol": [],
    }  # fmt: skip
    for r in rows:
        ref = peer(r, arm="torch-f64")
        if ref is None or r["arm"] == "torch-f64":
            continue
        kind = "implementation" if r["arm"].startswith("fortran") else "precision"
        if r["arm"].endswith("tol0"):
            kind = "float32_ll_tol"
        contrasts[kind].append(dict(arm=r["arm"], **contrast(ref, r, W, H)))
    # The scale for all of the above: the same float64 code from two seeds.
    for r in rows:
        if r["arm"] == "torch-f64" and r["mode"] == "matched":
            for s in SEEDS[SEEDS.index(r["seed"]) + 1 :]:
                other = peer(r, seed=s)
                if other is not None:
                    contrasts["start"].append(contrast(r, other, W, H))
    raw = HERE / "raw"
    for r in rows:  # workers shared a busy host, so their wall times mean nothing
        del r["wall_s"]
    (raw / "controlled_fits.json").write_text(json.dumps(rows, indent=1) + "\n")
    (raw / "controlled_contrasts.json").write_text(
        json.dumps(contrasts, indent=1) + "\n"
    )
    np.savez_compressed(raw / "controlled_unmixing.npz", **W)
    report(contrasts, rows)
    return 0


def report(contrasts: dict, rows: list[dict]) -> None:
    def table(name: str, cs: list[dict]) -> None:
        if not cs:
            return
        print(f"\n### {name}")
        print("arm | ch | frames | k | newton | mode | iters | n | |dLL| max | "
              "|dLL64| max | mean corr (worst) | min corr | <0.95 | amari max | stops")  # fmt: skip
        groups: dict = {}
        for c in cs:
            key = (c.get("arm", "f64 seeds"), c["channels"], c["frames"],
                   c["newton"], c["mode"], c["max_iter"])  # fmt: skip
            groups.setdefault(key, []).append(c)
        for key, g in groups.items():
            stops = sorted({(tuple(c["a_stop"]), tuple(c["b_stop"])) for c in g})
            shown = "; ".join(f"{a[1]}@{a[0]}/{b[1]}@{b[0]}" for a, b in stops)
            print(
                f"{key[0]} | {key[1]} | {key[2]} | {g[0]['k']:.0f} | {int(key[3])} | "
                f"{key[4]} | {key[5]} | {len(g)} | "
                f"{max(abs(c['ll_difference']) for c in g):.1e} | "
                f"{max(abs(c['ll_float64_difference']) for c in g):.1e} | "
                f"{np.mean([c['mean_corr'] for c in g]):.7f} "
                f"({min(c['mean_corr'] for c in g):.7f}) | "
                f"{min(c['min_corr'] for c in g):.7f} | "
                f"{sum(c['components_below_0_95'] for c in g)} | "
                f"{max(c['amari'] for c in g):.1e} | {shown}"
            )

    for name, cs in contrasts.items():
        table(name, cs)
    print(f"\n{len(rows)} fits")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="claim and run the fits of one group")
    r.add_argument("--group", choices=GROUPS, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    r.add_argument("--only", help="run only fits whose id contains this")
    c = sub.add_parser("collect", help="compare the fits and write raw/")
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--partial", action="store_true", help="accept missing fits")
    args = ap.parse_args()
    return run(args) if args.command == "run" else collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
