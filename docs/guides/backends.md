# Backends & Devices

pamica ships one primary PyTorch backend behind the [`AMICA`](../api/amica.md)
interface, plus an optional Apple-GPU backend, a legacy NumPy reference, and
the Fortran reference binary itself as a native backend.

## Backends

| Backend | Class | Role |
|---|---|---|
| PyTorch natural-gradient EM | [`AMICATorchNG`](../api/torch-backend.md) | **Default.** Fortran-parity backend; CUDA / CPU, and float32 on MPS. |
| MLX (Apple GPU) | [`AMICAMLXNG`](../api/mlx-backend.md) (`pamica.mlx_impl`) | Optional Apple-Silicon GPU backend; float32 only. |
| NumPy reference | [`AMICA_NumPy`](../api/numpy-backend.md) | Legacy oracle + CLI; carries the same parity fixes, generalized Gaussian only. |
| Native Fortran | [`AMICANative`](../api/native-backend.md) | Runs the reference binary on your data; the parity oracle. |

The `AMICA` wrapper and the MNE wrapper `AMICAICA` build `AMICATorchNG` by default and `AMICAMLXNG` with `backend="mlx"`
(see [Selecting a backend](#selecting-a-backend)).
As of epic #278 the MLX backend carries the full `AMICATorchNG`-equivalent surface
(all pdf families, Newton, rejection, persistence, EEGLAB export, MIR/PMI),
and since epic #324 every wrapper convenience runs on it too.
See the [backend table](amica-differences.md#backend-differences).

## Selecting a backend

Pass `backend="mlx"` to `AMICA` or `AMICAICA` to fit on the Apple GPU (issue #313):

```python
from pamica import AMICA

model = AMICA()                  # AMICATorchNG: float64, Fortran parity (the default)
model = AMICA(backend="mlx")     # AMICAMLXNG: Apple GPU, float32
```

Everything the wrappers offer works on both backends:
`fit` with any backend keyword (`pcakeep`, `seed`, `n_restarts`, ...), `from_params_file`,
`transform` and the matrix accessors, the degenerate-fit contract (`converged_`, `is_fitted_`, `stop_reason_`),
`save`/`load`, the EEGLAB export and the MNE path.

- `backend="mlx"` needs MLX (`uv pip install mlx` or the `mlx` extra; Apple Silicon only).
  Without it the constructor raises `ImportError`, and `import pamica` never imports MLX either way.
- `device` and `dtype` are PyTorch-only.
  MLX always runs on its default device (the Apple GPU) in float32,
  so `AMICA(backend="mlx", device=...)` and `fit(..., dtype=...)` on an MLX model raise `ValueError`.
- The default stays `"torch"`, the float64 Fortran-parity path; there is no automatic selection.
- The wrappers build only these two backends.
  The legacy NumPy backend and the native binary are used directly, as `AMICA_NumPy` (which reads a parameter file itself, `params_file=`)
  and `AMICANative` (which takes Fortran `input.param` keys as keywords); see [the backend table](amica-differences.md#backend-differences).
- `AMICA.from_params_file` is the wrapper's parameter-file entry point;
  `AMICAICA` takes its settings as `fit` keywords instead.
- `AMICA.from_params_file(path, backend="mlx")` stores the file's settings on the instance;
  `fit` then passes them to `AMICAMLXNG`'s own constructor as defaults (an explicit `fit` keyword wins)
  and names any setting that backend cannot take in its "not applied" warning.
- `save` records the backend (`format_version` 2), so `AMICA.load` restores the model on the backend that fit it.
  Files written before backend selection (version 1) still load, as PyTorch models.
  The backend payload inside the file carries its own format version (see [the differences guide](amica-differences.md#component-sharing-compares-and-ties-components-issue-334)):
  a model saved before issue #334 loads unchanged unless `share_comps` had merged components, in which case `load` asks for a refit.
  Loading an MLX model needs MLX installed and takes no `device`.

The raw classes stay available for direct use (`from pamica.mlx_impl import AMICAMLXNG`),
but the wrappers are the supported route: they add the `converged_`/`stop_reason_` record, the params-file reader, `.pt` `save`/`load` and the MNE export.
The raw classes refuse output from a degenerate fit too (issue #306), with the same `pamica.DegenerateFitError`.

### Precision on the MLX backend

MLX computes in float32 (about 7 significant digits), so an MLX fit is float32-consistent rather than float64-parity.
On the bundled 32-channel sample, the same data, seed and 10 iterations through both wrappers give the same components in the same order
(Hungarian-matched source correlation above 0.9999999, with and without `pcakeep`)
and log-likelihoods within 5e-6 of each other.

`get_sphere()`, `get_mean()` and `get_model_center()` return float64 arrays on both backends.
An MLX fit's mean and per-model centers are float32 values;
its sphere is the float64 matrix it was built from, which its float32 GPU computation agrees with to float32 rounding.
After `AMICA.load`, an MLX model's sphere is the saved float32 sphere, upcast.

In the MNE path, `AMICAICA(backend="mlx")` exports through the same float64 accessors.
`get_sources` agrees with the MLX `transform` to float32 tolerance (measured 2-3e-7 relative, reduced to full rank),
and excluding a component removes its back-projection to the same tolerance.
Reconstruction does not inherit the float32 rounding:
`apply` with nothing excluded returns the input to float64 round-off (measured 1.4e-15 with `pcakeep=20`), the principal component analysis (PCA) residual included,
because MNE's mixing is the float64 pseudo-inverse of the exported unmixing and the PCA basis is orthonormal.

### End to end on the Apple GPU

A per-session workflow for average-referenced electroencephalography (EEG), whose rank is `n_channels - 1`:

```python
import mne
from pamica import AMICA
from pamica.mne_compat import AMICAICA

# X is your own (n_channels, n_samples) array
model = AMICA(backend="mlx").fit(X, pcakeep=X.shape[0] - 1, seed=42)
sources = model.transform(X)                # float32, (n_channels - 1, n_samples)
maps = model.get_sensor_mixing_matrix()     # scalp maps, (n_channels, n_channels - 1)
model.write_amica_output("amicaout")        # EEGLAB: loadmodout15('amicaout')

model.save("model.pt")                      # records backend="mlx"
model = AMICA.load("model.pt")              # back on the MLX backend

# The same settings from your own Fortran input.param or JSON params file:
model = AMICA.from_params_file("/path/to/input.param", backend="mlx").fit(X)

# MNE: fit from a Raw, then remove a component (the PCA residual is kept).
# Replace the path with your own raw EEGLAB recording (.set).
raw = mne.io.read_raw_eeglab("/path/to/your_recording.set", preload=True)
n_eeg = len(mne.pick_types(raw.info, eeg=True))  # good EEG channels
ica = AMICAICA(backend="mlx", random_state=42)
ica.fit(raw, picks="eeg", pcakeep=n_eeg - 1)
clean = ica.apply(raw.copy(), exclude=[0])
```

`write_amica_output` runs before `save` here because a model restored by `load` carries no per-sample log-likelihood,
so its export omits the `LLt` file (with a warning).

## Device selection

With the PyTorch backend, `AMICA(device=...)` accepts `"cuda"`, `"cpu"`, `"mps"`, or `None` (auto):

- **`None` (auto)**: picks MPS, then CUDA, then CPU, whichever is available first.
  For a float64 fit (the default) the `AMICATorchNG` constructor moves an MPS pick to the CPU and logs a warning, because MPS cannot represent float64,
  so on a Mac a default fit runs on the CPU and a `dtype=torch.float32` fit on MPS.
  The wrappers pass `device` through to it, so `AMICA`, `AMICAICA`, `AMICA.load` and the raw `AMICATorchNG` all choose the same way (issue #354).
- **`"cuda"`**: the bit-safe path for float64 Fortran parity on NVIDIA GPUs.
- **`"mps"`**: requires `dtype=torch.float32`, and raises `ValueError` at the float64 default.
  Note that PyTorch-MPS is not a
  performance win for AMICA (see below); prefer the MLX backend on Apple hardware.

## Precision: float64 vs float32

- **float64**: the default; required for Fortran-parity runs. CUDA float64
  agrees with the CPU log-likelihood to ~5 significant digits.
- **float32**: required on the Apple GPUs (MPS/MLX have no float64);
  it computes with about 7 significant digits, so it is float32-consistent rather than float64-parity. It is not a general speedup: CUDA is
  overhead-bound so float32 is about as fast as float64, while on CPU float32 is
  modestly faster and scales better across cores. The Apple-GPU speed win comes
  from the MLX backend (see below), not float32 itself. Use it for exploratory or
  large-scale runs where exact reference parity is not required.

From the same start and for the same number of iterations, the two precisions reach the same solution.
On the bundled sample, with Newton off, 8 to 32 channels, 2000 matched iterations and three seeds,
PyTorch float32 and MLX end within 1.2e-5 of the float64 log-likelihood, and every component matches at a correlation of 0.997 or higher.
With Newton on, at 32 channels, the largest log-likelihood gap is 1.5e-5 and the lowest component correlation 0.9949.
That is far closer than two float64 fits from different seeds come to each other
([the controlled contrasts](validation.md#precision-and-implementation-measured-separately)).

A float32 log-likelihood resolves steps of about 2.4e-7 at the usual values near -3.4,
and late in a long fit the gains per iteration are smaller than that.
So a float32 fit, on PyTorch or MLX, lowers its learning rate only when the likelihood falls by more than its rounding error:
`float32_ll_tol` (8 float32 epsilons, 9.5e-7) times `max(1, |LL|)`.
It also measures the `min_dll` stop over many iterations, because the default `1e-9` is far below one float32 step.
Expect a long float32 fit to run to `max_iter`;
to stop it once the likelihood is flat to float32 precision, pass a larger `min_dll`, for example `1e-7`.
`float32_ll_tol=0` counts every decrease, as float64 fits and the reference do
([why, with measurements](amica-differences.md#float32-fits-ignore-decreases-within-rounding-error-issue-362)).

## Performance on real EEG

- On **Apple Silicon**, the **MLX backend is the fastest path**.
  On the bundled sample at the default `block_size=8192` it takes 5 to 14 ms/iteration from 8 to 32 channels,
  against 14 to 22 ms for PyTorch float32 on the CPU and 16 to 28 ms for float64.
  **PyTorch-MPS** runs at two speeds there, 20 to 25 or 28 to 41 ms at 32 channels, and is slower than the CPU most of the time;
  at `block_size=512` it took 136 to 308 ms, against 140 to 157 ms on the CPU,
  so prefer MLX over `device="mps"`.
  See [the bundled-sample timings](validation.md#bundled-sample-every-apple-silicon-backend) and [Block-size sensitivity](validation.md#block-size-sensitivity).
- On **NVIDIA**, CUDA float64 is the bit-safe path (~4.5x over a 16-thread CPU, warmed).
  On the 70-channel recording at `block_size=512` it took 38.6 ms/iteration on an RTX 4090 and float32 36 ms, since CUDA is overhead-bound at EEG scale
  (commit b923b8a, 2026-07-08; not re-measured since, because that host and recording were not available).
- On **CPU**, a larger `block_size` is the main lever, and threads help up to a point:
  around 4 threads was the sweet spot in the laptop sweep at `block_size=512`, with 8+ regressing.

With the same settings and the same start, the backends' log-likelihoods after 25 iterations of the throughput sweep agree to 1e-5 at 32 and 48 channels;
at 70 channels on its 30000 frames ($k\approx6$) they differ by up to 1e-3, about the effect of perturbing one sample by 1e-9 µV
([details](validation.md#cross-backend-log-likelihood-agreement-single-model)).

!!! note "Cross-backend equivalence and data adequacy"
    Whether two backends recover the *same* independent components depends on how
    well-determined the decomposition is (the data-adequacy factor
    `k = frames / channels^2`). See the channel and frame sweeps in
    [Validation & Parity](validation.md#data-adequacy-and-cross-backend-equivalence).
