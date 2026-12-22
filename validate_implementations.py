#!/usr/bin/env python
"""Run the validation harness from a source checkout.

The harness lives in :mod:`pamica.validate`, which an installed pamica runs as
``python -m pamica.validate`` (issue #363). This script takes the same options
and re-exports the module's names, so ``python validate_implementations.py``
and ``from validate_implementations import ...`` both work from a checkout.
"""

from pamica.validate import *  # noqa: F403
from pamica.validate import _NG_PARAMS, _run_wrapper_amica, main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
