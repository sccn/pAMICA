# Native backend (AMICANative)

`AMICANative` runs the **real AMICA Fortran reference binary** as a fourth
backend, alongside the [PyTorch](torch-backend.md), [MLX](mlx-backend.md) and
[NumPy](numpy-backend.md) backends. Because it executes the literal reference
implementation, it is the strongest possible parity oracle: rather than checking
pamica *against* Fortran, you can run Fortran *as* a pamica backend, with no
separate toolchain to build or drive.

The reference is built dependency-free (a single-rank MPI shim removes the Open
MPI runtime, on top of the no-MKL recipe) and released as a self-contained binary
per platform. The engine resolves the binary for your host, downloads it from the
GitHub release on first use (verifying its SHA-256), caches it, and runs it.

```python
import numpy as np
from pamica import AMICANative

# X is (n_channels, n_samples) of real EEG/EMG.
model = AMICANative(n_models=1, n_mix=3).fit(X)

out = model.output_             # an AmicaOutput (W, A, mixing/unmixing, LL, ...)
sources = model.transform(X)    # source activations, EEGLAB variance order
```

`fit` writes the data and a full `input.param` (so it does not depend on an
installed `sample_data`), runs the binary, and loads the result with
`loadmodout`, exposed as `model.output_` (a
`pamica.numpy_impl.load.AmicaOutput`). `n_models` and `n_mix` are friendly aliases;
any Fortran `input.param` field (`max_iter`, `lrate`, `pdftype`, `do_newton`,
...) can be passed as a keyword. A collapsed fit (non-finite weights) is raised
as a clear degenerate-fit error rather than an opaque SVD failure.

`threads` sets how many threads the binary runs with, for example `AMICANative(threads=4)`.
The binary takes its thread count from `max_threads` in `input.param` and overrides `OMP_NUM_THREADS` with it,
so the engine writes `threads` as `max_threads` and sets `OMP_NUM_THREADS` to the same value.
You can pass `max_threads` as a keyword instead; passing both with different values raises a `ValueError`.
With neither, the binary runs with 10 threads.
Through 0.4.0, `threads` set only `OMP_NUM_THREADS`, so the binary kept `max_threads` (issue #358).

The `input.param` it writes carries pamica's shared defaults (issue #354),
the values the PyTorch, MLX and NumPy backends default to, under the binary's keywords:
`lrate` 0.1, Newton off, `max_iter` 100, `do_opt_block` off, `pdftype` 0, and so on
([Default settings](../guides/amica-differences.md#default-settings-issue-354) has the full table).
The binary's `block_size` counts one thread's share of a block, and it processes no block at all,
writing an all-NaN fit, when `max_threads * block_size` exceeds the samples (issue #292).
Unless you pass `block_size`, the engine writes pamica's 8192-sample block, capped at the data's length, divided by the thread count (10 unless `threads` or `max_threads` is given),
so a default run keeps pamica's block and leaves the binary at least one block whenever there are as many samples as threads.
A `block_size` you pass is written as is, up to `n_samples // max_threads`;
a larger one raises a `ValueError` before the binary runs.
With fewer samples than threads no `block_size` is valid, so every run raises that error, a default one included.
pamica settings the binary has no keyword for, such as `keep_best` and `mineig_rel`, are not written,
so the binary returns its last iterate and applies the absolute `mineig` floor.
Keys only the binary reads (`max_threads`, `byte_size`, `writestep`, the `load_*` and `update_*` switches) keep the bundled `input.param`'s values unless you set them.
Before issue #354 the engine wrote the bundled `pamica/sample_data/input.param`'s settings instead
(`lrate` 0.05, Newton on from iteration 50, `max_iter` 2000, `block_size` 512).
To run as that file or an EEGLAB-written one configures the binary, pass the file's settings as keywords
([Reproducing an EEGLAB run](../guides/amica-differences.md#reproducing-an-eeglab-run) shows how).

## Binary resolution and caching

The engine downloads each release's binary for the host once and caches it under the release tag:

- **Cache location:** `<cache>/<tag>/<asset>`, for example `~/.cache/pamica/bin/v0.4.0/amica15-linux-x64`.
  `<cache>` is `~/.cache/pamica/bin`, or `$XDG_CACHE_HOME/pamica/bin` when that variable is set; `PAMICA_NATIVE_CACHE` overrides both.
- **`version="latest"` (the default) follows new releases:**
  every call looks up the newest release tag on GitHub, with a 5-second timeout, and downloads that release's binary if it is not cached yet.
- **A pinned `version`, such as `"v0.3.3"`, stays on that release:**
  once its binary is cached, it needs no network.
- **Fallback:** if the lookup or the download fails (a download that receives no data for 30 seconds counts as failed), or the cache directory cannot be written,
  `"latest"` uses the newest cached release and logs a warning with the reason, the tag and the path.
  A shared read-only cache therefore keeps working when a new release is published.
  A binary under `latest/`, where pamica 0.4.0 and earlier cached the default, has no recorded release,
  so it is used only when no tagged binary is cached.
  With nothing cached, the resolver raises an error.
- **Offline use:** `pamica.native.resolve(download=False)` never uses the network.
  It returns the newest cached release (or `latest/`, as above) without a warning, or the cached binary of a pinned `version`, and raises an error when there is none.
- **Which binary ran:** the `pamica.native.resolver` logger reports the release tag, SHA-256 and path of the binary in use at `INFO` level.
- **Replacing a binary that does not start,** for example the 0.4.0 Linux asset on a host with glibc 2.28:
  run `python -m pamica.native` while connected to cache the newest release, which later offline runs then use.
- **Integrity:** the download is staged in a temporary directory, verified
  against its `.sha256` release asset, marked executable, and only then moved
  atomically into the cache. A file therefore exists at the cache path only once
  it has passed its checksum; a failed or tampered download never runs.
- **Platforms:** prebuilt binaries are attached to each release for macOS arm64,
  Linux x64, Linux arm64 and Windows x64. Windows arm64 remains unavailable as a
  native binary (checked 2026-12-22, [#173](https://github.com/sccn/pAMICA/issues/173)):
  MSYS2 `CLANGARM64` still lacks `mingw-w64-clang-aarch64-gcc-fortran`
  (`release-binaries.yml` keeps the `windows-arm64` target as an experimental `continue-on-error` job;
  alternative `flang`/`lfortran` packages exist there but are unverified with
  `native/build.sh` and `amica15.f90`). `pamica.native.resolver` therefore maps
  `windows-arm64` to `amica15-windows-x64.exe`, which runs under Windows 11 ARM's
  x64 emulation.
  The Linux binaries need glibc 2.28 or newer.
  That covers Red Hat Enterprise Linux 8 and its rebuilds (Rocky Linux, AlmaLinux), Ubuntu 20.04, Debian 10 and later releases of each.
  The release job checks the floor on every build; the 0.4.0 Linux assets need glibc 2.38.

Install the binary explicitly (for example to pre-populate the cache in an
offline or CI environment):

```bash
python -m pamica.native                 # download + cache the latest release binary
python -m pamica.native --version v0.2.1 # a specific release
python -m pamica.native --print         # print the cached binary's path; no network
```

## Using a local build

Set `PAMICA_NATIVE_BINARY` to a locally built binary to bypass the resolver
entirely (this is what the tests use, and the fallback on a platform with no
prebuilt asset):

```bash
export PAMICA_NATIVE_BINARY=/path/to/amica15
```

Build one with `native/build.sh` (gfortran + LAPACK; the single-rank MPI shim
means no MPI runtime is required). If no prebuilt binary matches your host and
`PAMICA_NATIVE_BINARY` is unset, the resolver raises a clear, actionable error
pointing at the build script.

## Validation harness

`validate_implementations.py` can source the reference through this engine
instead of the bundled macOS-only `amica15mac` fixture, so the real Fortran
reference can be compared against pamica's backends on any platform
(`--backend torch`, the default, or `numpy`, `mlx`, a comma-separated list, or `all`):

```bash
# Resolve/download the native binary (or honor PAMICA_NATIVE_BINARY):
uv run python validate_implementations.py --native-engine

# Or point at a specific binary, and compare every backend against it:
uv run python validate_implementations.py --fortran-binary /path/to/amica15 --backend all
```

::: pamica.native.engine.AMICANative
