"""
Canonical package for the robot system.

The historical ``voice`` package now acts as a compatibility namespace.
New code should import from ``robot`` to reflect that this repository
covers audio, perception, planning, control, and execution.
"""

__all__ = ["agents", "audio", "control", "perception", "utils"]
