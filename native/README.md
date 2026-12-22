# Native AMICA build (dependency-free, portable)

Builds the Adaptive Mixture Independent Component Analysis (AMICA) Fortran reference (`amica15.f90`, `amica15_header.f90` + `funmod2.f90`) into a
self-contained binary with **no MPI runtime, no MKL, and no vendor math library**,
so it can be shipped as a release asset and run on any supported platform (macOS,
Linux x64/arm64, Windows x64/arm64) without the user installing a toolchain.

This is epic #165 phase 1. It extends sccn/amica PR #53's vendor-neutral recipe:

| dependency removed | how | file |
|---|---|---|
| Intel MKL | `-cpp` skips the `#ifdef MKL` branches | (build flags) |
| AMD LibM (`vrda_exp`/`vrda_log`) | libm exp/log loops | `vmath_shim.c` |
| Open MPI runtime | single-rank MPI shim | `mpi_single.f90` + `mpi_single.c` |
| ifort-only `random_seed` | portable full-size seed array + reproducible `seed` param (PR #54, supersedes #53) | `patch_sources.py` |

LAPACK/BLAS remains, satisfied by Apple's Accelerate framework on macOS (a system
framework, always present) and by static OpenBLAS in the Linux and Windows release
binaries; a local build can link any static or shared LAPACK and BLAS.

## The single-rank MPI shim

`amica15.f90` is an MPI + OpenMP + LAPACK program, but pamica always runs it as
one process. Every MPI collective it uses (`BCAST`, `REDUCE`, `ALLREDUCE`,
`BARRIER`, `GATHER`, `COMM_SPLIT`, ...) is trivial for a single rank: broadcast is
a no-op, reduce/gather is a copy, barrier is a no-op. `mpi_single.f90` supplies
only the named constants (`use mpi`), with the datatype constants set to their
size in bytes; `mpi_single.c` implements the ~11 subroutines as external
procedures, so the generically-typed `BCAST`/`REDUCE`/`GATHER` calls compile under
`-fallow-argument-mismatch` and single-rank `REDUCE`/`GATHER` reduce to
`memcpy(recv, send, count * datatype)`.

## Build

```bash
bash native/build.sh                     # shim build (gfortran, no MPI) -> native/amica15_shim
MPI_MODE=mpi bash native/build.sh        # reference build (mpif90 + real Open MPI)
```

Toolchain (per sccn/amica PR #53): gfortran (+ a C compiler). No `mpif90` needed
for the shim build. macOS: `brew install gcc`; Debian/Ubuntu:
`sudo apt-get install -y gfortran liblapack-dev libblas-dev`.

## Release binaries (cross-platform)

`.github/workflows/release-binaries.yml` builds this recipe for each target, on a native
runner (inside a container for Linux), and attaches the checksummed binaries to the GitHub release:

| target | runner | LAPACK/BLAS | link |
|---|---|---|---|
| macos-arm64 | macos-26 | Accelerate (system) | static Fortran runtime -> only Accelerate + libSystem |
| linux-x64 | ubuntu-latest, in a `rockylinux:8` container | static OpenBLAS | static Fortran and OpenMP runtimes, dynamic glibc (floor 2.28) |
| linux-arm64 | ubuntu-24.04-arm, in a `rockylinux:8` container | static OpenBLAS | as above |
| windows-x64 | windows-latest (MSYS2 MINGW64) | static OpenBLAS | `-static` (no MSYS2 DLLs) |
| windows-arm64 | windows-11-arm (MSYS2 CLANGARM64) | static OpenBLAS | `-static`; experimental (`continue-on-error`; see status below) |

### `windows-arm64` status (checked 2026-12-22, issue #173)

The `windows-arm64` job remains experimental (`continue-on-error: true`) because MSYS2
`CLANGARM64` still has no native GNU Fortran package:

- `mingw-w64-clang-aarch64-gcc-fortran` returns HTTP 404 on `packages.msys2.org`, and
  the `release-binaries.yml` run of 2026-12-22 ([50936565487](https://github.com/sccn/pAMICA/actions/runs/50936565487),
  job `windows-arm64`) failed in `Set up toolchain (Windows)` with
  `error: target not found: mingw-w64-clang-aarch64-gcc-fortran`.
- Alternative `CLANGARM64` Fortran compilers are now packaged
  (`mingw-w64-clang-aarch64-flang` `23.1.8-1` and `mingw-w64-clang-aarch64-lfortran` `0.71.0-1`,
  alongside `mingw-w64-clang-aarch64-openblas` `0.3.34-1` and `mingw-w64-clang-aarch64-python` `3.14.11-1`),
  but `native/build.sh` uses GNU-specific flags (`-std=legacy`, `-fallow-argument-mismatch`,
  `-static-libgfortran`, `-static-libgcc`, `-ffree-line-length-none`). LLVM `flang` previously
  failed on legacy F90 flags such as `-std=legacy` and `-fallow-argument-mismatch`, and `flang`
  `23.1.8-1` (as well as `lfortran` `0.71.0-1`) has not yet been re-tested against `amica15.f90`
  for static linking or parity.
- **Fallback:** `pamica.native.resolver` maps `windows-arm64` to the `amica15-windows-x64.exe`
  release asset (and its `.sha256` checksum), which Windows 11 ARM runs under x64 emulation.

### License notices

The release binaries are the AMICA Fortran reference built by the recipe above, so they carry the license notice of AMICA and the notices of the libraries they link.
The AMICA sources are licensed under the Berkeley Software Distribution (BSD) 2-Clause license, which requires its copyright notice and conditions to accompany each binary redistribution.
The notice is reproduced below.
The OpenBLAS and GCC runtime notices are in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

```text
BSD 2-Clause License

Copyright (c) 2015-2020, Jason Palmer and contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### The Linux glibc floor

A Linux binary needs at least the glibc it was built against.
The Linux targets therefore build in a Rocky Linux 8 container (glibc 2.28),
so they load on Red Hat Enterprise Linux 8 and its rebuilds, Ubuntu 20.04, Debian 10 and anything newer.
Built on the runner image instead, the 0.4.0 assets needed glibc 2.38 (issue #370).

`native/check_glibc_floor.sh` enforces the floor in the release job:

```bash
bash native/check_glibc_floor.sh dist/amica15-linux-x64 2.28 '^(libc|libm|libdl|libpthread|libmvec|librt)\.so\.|^ld-linux'
```

It exits 1 when any glibc symbol version is above the floor
(a binary linked with `-z pack-relative-relocs` counts as needing glibc 2.36),
or when the optional third argument, a regular expression, does not match every shared library the binary needs.
The release job passes the glibc libraries, which keeps `libgomp.so.1` from creeping back in.
It exits 2 when the binary cannot be read, so a damaged file is never reported as passing.

The workflow also runs on a pull request that changes `native/` or the workflow itself.
That builds every target without publishing anything, so a recipe change is tested before the next release.

Two choices in the Linux build follow from the container:

- **BLAS and LAPACK come from the serial `openblas-static` package,** because Rocky 8 packages no static reference BLAS.
  The serial flavor starts no threads of its own, so it does not compete with the OpenMP threads of the fit.
  Static OpenBLAS carries kernels for every x86-64 CPU generation,
  so the stripped linux-x64 asset is about 25 MB (the 0.4.0 asset was 1 MB); the Windows asset, which also links static OpenBLAS, is 33 MB.
- **`libgomp` is linked from its archive.**
  The gcc-toolset's `libgomp.so` is a linker script that resolves to the system's GCC 8 library,
  which is older than the compiler and can lack `GOMP_*` versions the compiled code requests.
  The archive calls `dlopen` (offload plugins), hence `-ldl`, and `--as-needed` then drops the unused shared dependency.

Each target is smoke-tested (a 2-iteration fit on the bundled sample EEG must
produce a finite negative LL) before its binary is uploaded, so a binary that
cannot run on its platform fails the job rather than shipping. Run the workflow
manually (`workflow_dispatch`) to validate without cutting a release. Platform
specifics live in the workflow matrix; `native/build.sh` reads `LAPACK_LIBS` and
`EXTRA_LDFLAGS` from it.

## Validation

`validate_shim.sh` proves the shim is **mathematically identical to real Open MPI**,
not just "converges to a plausible LL". It builds the same patched source with the
shim and with `mpif90`, pins the RNG seed, runs one iteration on the bundled sample
EEG, and asserts agreement to ~machine epsilon:

```
LL max|diff| = 8.9e-16,  W/A = 1.7e-18,  all params <= 5e-16   (PASS, tol 1e-12)
```

One iteration is the discriminating window: AMICA's optimizer chaotically amplifies
last-bit differences over iterations (cf. #51/#27), so a genuine shim bug would
show as an O(1) iter-1 difference, while the residual here is compile-driver
roundoff (`gfortran` direct vs the `mpif90` wrapper). `build.sh` self-verifies the
shim binary links no real MPI runtime (`otool -L`/`ldd`/`objdump`, per host) and
fails the build if one leaked onto the search path.
