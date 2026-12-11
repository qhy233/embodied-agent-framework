"""
Compatibility namespace kept for legacy imports.

The canonical package name is now ``robot`` because this codebase covers
far more than voice input: planning, control, perception, execution, and
audio all live under the same system.
"""

__all__ = ["agents", "control", "perception", "audio", "utils"]
