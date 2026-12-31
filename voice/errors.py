"""Errors for optional voice capabilities."""


class VoiceDependencyError(RuntimeError):
    """Raised when an optional voice dependency or credential is unavailable."""
