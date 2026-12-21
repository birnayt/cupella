"""CUPELLA: open-source, zero-tuning, entrapment-audited DIA/DDA proteomics."""

from __future__ import annotations

__version__ = "0.3.1"

from .engine import CupellaResult, search

__all__ = ["__version__", "CupellaResult", "search"]
