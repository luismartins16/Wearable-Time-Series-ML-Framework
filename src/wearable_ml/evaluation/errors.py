"""Domain-specific failures for standalone evaluation."""


class EvaluationError(RuntimeError):
    """Base error for evaluation failures."""


class CheckpointSelectionError(EvaluationError):
    """Raised when a checkpoint was not selected from validation evidence."""


class CheckpointIntegrityError(EvaluationError):
    """Raised when checkpoint content does not match its recorded SHA-256."""


class EvaluationDataError(EvaluationError):
    """Raised when windows, labels, and metadata are not aligned."""


class EvaluationOutputError(EvaluationError):
    """Raised when an immutable evaluation output cannot be written safely."""
