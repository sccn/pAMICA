"""Exceptions that pamica raises by name."""

from typing import Optional


class DegenerateFitError(RuntimeError):
    """The fit ended degenerate, so its model holds no usable output (issue #50).

    Raised where a degenerate model is refused (``transform``, the accessors,
    saving and exporting), and where a fit cannot go on because its sphere is
    non-finite or, on the MLX backend, its unmixing matrix is singular. On the
    PyTorch backend a singular matrix raises ``torch.linalg.LinAlgError``, also
    a ``RuntimeError``, which only ``pop_runamica`` turns into this class.

    Parameters
    ----------
    message : str
        What was refused, why, and what to change before refitting.
    stop_reason : str, optional
        See the attribute. Optional so that the exception can be pickled, for
        example by a worker process.

    Attributes
    ----------
    stop_reason : str or None
        Why the fit stopped, such as ``"nan_ll"`` or ``"nan_params"``; the
        model's own ``stop_reason``, which :class:`~pamica.AMICA_NumPy` words
        as a sentence. :class:`~pamica.AMICANative` gives ``"nan_params"`` for
        non-finite weights, since the binary reports no reason.
        ``stop_reason`` is not a degenerate reason when only the check of the
        parameters or of the sphere found the non-finite value.
    """

    def __init__(self, message: str, stop_reason: Optional[str] = None):
        super().__init__(message)
        self.stop_reason = stop_reason
