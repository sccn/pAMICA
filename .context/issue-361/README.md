# Issues #209 and #361: controlled precision contrast and benchmark refresh

Run on 2026-12-22 with the package at 4d69a98
(after the float32 tolerance of #362, the shared start of #359 and the seeded benchmarks of #360).
Host: Apple M4 Pro, 14 cores, 64 GB, macOS 27; PyTorch 2.12.1, MLX 0.32.0, NumPy 2.5.0;
reference: the v0.3.3 native binary (SHA-256 `c8b2ac7f...`).
Data: the bundled sample EEG only.
The results are written up in `docs/guides/validation.md`; its tables come from `render_tables.py`.

| Script | Measures | Raw record |
|---|---|---|
| `controlled_precision.py` | precision alone and implementation alone, one variable per contrast (#209) | `raw/controlled_fits.json` (settings, stop iteration, stop reason and log-likelihood of every fit), `raw/controlled_contrasts.json`, `raw/controlled_unmixing.npz` |
| `table1_seeded.py` | Table 1's bundled single-model tier with the seeded reference of #360 | `raw/table1_seeded_single.json` |
| `benchmarks/reproduce_table1.py --tier bundled --skip-single-model --threads 1 --native-version v0.3.3` | the multi-model ensemble with the seeded reference and matched `invsigmin` | `raw/table1_seeded_multi/` |
| `backend_timing.py` | ms per iteration and log-likelihood of every Apple Silicon backend, run twice | `raw/backend_timing.json`, `raw/backend_timing_repeat.json` |
| `block_size_spread.py` | the same by `block_size`, backends interleaved, every round kept; also with the package at df6b3ad | `raw/block_size_spread.json`, `raw/block_size_spread_df6b3ad.json` |
| `block_size_spread.py`, run in turn with the packages at df6b3ad, 4d69a98 and 47a4587 (`--package`) | whether pamica's changes moved the timings (they did not) | `raw/package_alternation.json` |
| `.context/issue-351/share_comps_counts.py` | ADR 0007's end-to-end and early-scan counts | `raw/share_comps_counts.json` |
| `.context/issue-351/precision_agreement.py` | MLX against PyTorch float64 at the harness settings | `raw/precision_agreement.json` |

## Notes on the runs

- The controlled fits ran on a host shared with other projects, so their wall times are not recorded.
  Timings come only from the two timing scripts, with this experiment's other workers paused and the GPU held through the host's GPU queue.
- PyTorch fits ran with 4 CPU threads at first and 1 later (`torch_threads` in each fit's provenance).
  The reference ran on one thread, where a seeded run is reproducible.
- `matched` fits turn every stop off (`use_min_dll`, `use_grad_norm`, and a negative `minlrate` and `min_nd`) and return the last iterate (`keep_best=False`).
  `default` fits keep pamica's defaults.
- `ll_float64` scores each arm's fitted parameters with the same float64 code,
  which separates the solution's quality from the rounding of a float32 log-likelihood.

## Not re-measured here

These need an RTX 4090 or the 70-channel ds002718 recording, and keep their original figures with their commit or date, and host, in the guide:
the cross-platform matrix (#87), the frame and channel sweeps (#87, #90), the CUDA and 70-channel timings (#77, #86),
the external tier of Table 1 and the 70-channel Newton runs (#351).
`.context/issue-209/precision_experiment.py` takes `--device cuda` and `--data` for a repeat there.
