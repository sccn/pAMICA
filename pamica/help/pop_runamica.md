# pop_runamica

Decompose a dataset by Adaptive Mixture Independent Component Analysis (AMICA) with pAMICA.

```python
EEG = pop_runamica(EEG)
EEG = pop_runamica(EEG, max_iter=500, do_newton=True, seed=1)
EEG = pop_runamica(EEG, backend="mlx")  # Apple GPU, needs pamica[mlx]
```

The menu item runs the defaults on the current dataset, without a dialog.
Continuous and epoched data are both accepted; every channel is used.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `n_models` | `1` | Number of ICA models |
| `n_mixtures` | `3` | Mixture components per source |
| `max_iter` | `2000` | Maximum number of iterations |
| `pcakeep` | `None` | Principal components to keep |
| `backend` | `"torch"` | `"torch"`, or `"mlx"` on Apple Silicon |
| `do_newton` | `False` | Use Newton updates |
| `do_reject` | `False` | Reject unlikely samples during the fit |
| `seed` | `None` | Seed of the initialization |
| `device` | `None` | PyTorch device; `None` picks one |
| `verbose` | `True` | Show progress |
| `return_com` | `False` | Also return the history command |

Other options, such as `lrate` and `block_size`, go to `pamica.AMICA.fit`.

## Result

A copy of the dataset, in which `icaweights`, `icasphere`, `icawinv` and `icachansind` hold the new decomposition.
`icaact` is left empty: EEGPrep computes it, and scales the components, when it stores the dataset.
In a script, call `EEG = eegprep.eeg_checkset(EEG)` to do the same.
Components are sorted by back-projected variance, highest first.
An earlier decomposition is replaced, and its ICLabel classification is removed.

`EEG["etc"]["amica"]` records the fit:

- its outcome: `final_ll`, `converged`, `stop_reason`, `n_iter`, `ll_history` (log-likelihood of every iteration), `rank`,
  `rejection_passes`, `n_good_samples` and `n_rejected_samples`;
- how it ran: `version`, `torch`, `backend`, `device`, `dtype`, `n_models`, `n_mixtures`, `seed`,
  and `settings` with every setting, defaults included;
- the parameters of every model: `gm`, `alpha`, `mu`, `sbeta`, `rho`, `W`, `c` and `data_mean`.

An absent value, such as `seed` when none was given or used, is an empty array.
A setting that another one overrides keeps the value it was given; `keep_best`, for example, is inactive under `do_reject`.
After a reload from a `.set` file, read arrays with `np.atleast_1d`, because one element comes back as a scalar.
Models are sorted by probability, and the ICA fields hold the first one.
`converged` is true for any usable fit, including one that stopped at `max_iter`; `stop_reason` tells them apart.
A fit that diverges raises `pamica.DegenerateFitError`, a `RuntimeError` with a `stop_reason`.

Documentation: <https://eeglab.org/pAMICA/guides/eeglab/>
