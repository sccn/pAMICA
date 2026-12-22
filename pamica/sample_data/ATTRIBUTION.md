# Sample data and reference artifacts: provenance and licenses

The files in this directory are third-party artifacts bundled solely to validate pamica against the reference Adaptive Mixture Independent Component Analysis (AMICA) implementation.
They are used for testing, documentation and the validation harness (`python -m pamica.validate`).

The installable `pamica` package (the wheel) includes the electroencephalography (EEG) sample and its parameter files,
`eeglab_data.fdt`, `eeglab_data.set`, `input.param` and `sample_params.json`, together with this file.
Everything else listed below is in the source repository only:
the `amica15mac` binary, the Fortran sources, `loadmodout15.m`, `amicaout/` and `pyresults/`.

- **`amica15mac`** - the reference AMICA binary (macOS x86_64), compiled from the
  AMICA source distributed by the Swartz Center for Computational Neuroscience
  (SCCN), UC San Diego: <https://github.com/sccn/amica> (Palmer, Kreutz-Delgado,
  and Makeig). It is covered by the Berkeley Software Distribution (BSD) 2-Clause
  license reproduced at the end of this file, which requires the notice to
  accompany binary redistributions. Redistributed here for parity testing only.

- **Fortran reference sources** (`pamica/amica15.f90`, `pamica/amica15_header.f90`,
  `pamica/amica17.f90`, `pamica/amica17_header.f90`, `pamica/funmod2.f90`) - the
  AMICA Fortran sources, kept one directory up.
  `amica15.f90`, `amica15_header.f90` and `funmod2.f90` build the native binaries
  (see `native/README.md`).
  They are covered by the same BSD 2-Clause license.

- **`loadmodout15.m`** - the AMICA output reader from the EEGLAB AMICA plugin
  (SCCN): <https://github.com/sccn/amica>. Used to document and check the EEGLAB
  round-trip. Its license is the BSD 2-Clause license of that repository, reproduced at the end of this file.

- **`eeglab_data.fdt`, `eeglab_data.set`** - the EEGLAB sample EEG dataset,
  distributed with EEGLAB (SCCN): <https://github.com/sccn/eeglab>. Used as real
  sample data for the tests and benchmarks.

- **`amicaout/`, `input.param`, `sample_params.json`, `pyresults/`** - reference
  AMICA output, parameter files, and derived results produced from the artifacts
  above for the validation harness.

If you redistribute or repackage these files, retain the attribution and comply
with the upstream SCCN/EEGLAB license terms.

## Reference AMICA license

The BSD 2-Clause license below is the upstream license of `sccn/amica`, as published in that repository's `LICENSE` file.
Its conditions cover the source files and binaries listed above.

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
