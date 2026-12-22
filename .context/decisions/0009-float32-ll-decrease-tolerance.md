# ADR 0009: A float32 fit ignores log-likelihood decreases within its rounding error

**Status:** accepted
**Date:** 2026-12-21
**Owner:** Seyed Yahya Shirazi

## Context

The reference halves `lrate` whenever `LL(iter) < LL(iter-1)` (amica15.f90:1056), and it computes in float64.
Late in a long fit the log-likelihood (LL) gains per iteration fall below what a float32 LL resolves,
so a float32 LL steps down about as often as up.
Each such step halved `lrate`:
the MLX fit of the 70-channel ds002718 recording counted 121 decreases and stopped on the `lrate` floor at iteration 952 of 2000 (issue #362).
On the bundled sample with the default stops, float32 fits ended even earlier, on `min_dll`:
its default of 1e-9 is about 240 times smaller than one float32 step at an LL of -3.4,
so six rounding steps without a gain look like convergence.

## Decision

Both comparisons are decided in `pamica/schedule.py`, which all three array backends call.

- `is_ll_decrease`: float64 keeps the strict `ll < prev_ll`.
  float32 counts a decrease only when `prev_ll - ll > float32_ll_tol * max(1, |prev_ll|)`,
  with `float32_ll_tol = 8 * 2**-23` (9.5e-7) by default.
- `is_small_gain`: float64 keeps `ll - prev_ll < min_dll`.
  float32 measures a `min_dll` below that tolerance over `ceil(tolerance / min_dll)` iterations,
  the span in which gains of `min_dll` add up to the tolerance.
  A decrease beyond the tolerance still counts as a small gain at once.

`float32_ll_tol` is a constructor setting of `AMICATorchNG` and `AMICAMLXNG`;
`0` restores both of the reference's comparisons.
A float64 fit ignores it, and the NumPy backend, which is float64 only, does not take it.

The factor of 8 comes from the rounding error itself,
measured as the change from one iteration to the next in the float32 LL minus the float64 LL of the same parameters
(bundled 32-channel sample, seed 42, in units of `2**-23 * |LL|`):

| Backend | `block_size` | Iterations | Largest change |
|---|---:|---:|---:|
| PyTorch float32, CPU | 8192 | 339 | 1.98 |
| MLX | 8192 | 439 | 1.74 |
| PyTorch float32, CPU | 512 | 189 | 3.05 |
| MLX | 512 | 199 | 3.66 |
| MLX | 128 | 99 | 8.23 |

The largest decrease in the two recorded 70-channel MLX fits (`block_size=512`) is 3.24 in the same units.
A factor of 4 would leave almost no margin at `block_size=512`; 8 leaves about twofold.

## Consequences

- float64 fits are bit-identical to before on PyTorch and NumPy, decreases, ratchets and `min_dll` stops included.
- Newton fits of the bundled sample now follow float64
  (`lrate=0.05`, `newtrate=1.0`, `newt_start=50`, `maxdecs=3`, 2000 iterations, default stops).
  Each float32 fit counts 3 decreases, as the float64 fit does.
  The gap is the final LL minus the float64 fit's; the correlation is the lowest over the matched components.

  | Seed | Backend | Before: iterations, gap, correlation | After: iterations, gap, correlation |
  |---:|---|---|---|
  | 42 | PyTorch float32 | 960, -3.6e-4, 0.9385 | 2000, +3.0e-6, 0.9999 |
  | 42 | MLX | 1082, -3.3e-4, 0.9445 | 2000, +5.7e-7, 1.0000 |
  | 7 | PyTorch float32 | 1090, -5.9e-5, 0.9969 | 2000, +1.9e-7, 1.0000 |
  | 7 | MLX | 987, -6.7e-5, 0.9967 | 2000, +1.9e-7, 1.0000 |

- A long float32 fit can now run to `max_iter` where it used to stop, and takes correspondingly longer.
  At the default `min_dll` the span is thousands of iterations.
  A larger `min_dll` gives an earlier stop: `1e-7` spans 33 iterations at an LL of -3.4.
- A real decrease smaller than the tolerance is not answered until it grows past it.
  In the fits above the LL dipped by up to 1.5e-5 below its running maximum before the response, against 4.7e-7 in float64, and recovered.
- Rounding error grows as blocks shrink, so at `block_size=128` some of it exceeds the default tolerance.
- The 70-channel fits of issue #362 were not repeated.

## Alternatives considered

- **Document the early stop and keep the strict comparison:** the float32 fit then ends short of the float64 solution for a reason unrelated to convergence.
- **A tolerance on the `lrate` response alone:** the MLX fit of seed 42 then stopped on `min_dll` at iteration 463, earlier than before,
  because six decreases below the tolerance in a row counted as six small gains.
- **A factor of 4 or 16:** on MLX, seed 42, factors 4, 8 and 16 end within 3e-7 of each other after 2000 iterations, so the margin over rounding error decided.
- **Accumulate the LL in float64:** Apple GPUs have no float64, and the per-sample values would still carry float32 error.

## Receipts

- Issues #362, #351 (`.context/issue-351/raw/newton_mlx`) and #90.
- amica15.f90:1051-1097 (the decrease response and the stops).
- `pamica/tests/test_float32_lrate_tolerance.py`.
