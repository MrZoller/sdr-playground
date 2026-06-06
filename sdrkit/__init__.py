"""sdrkit -- a from-scratch SDR/DSP toolkit.

Import-clean and dependency-light: the package itself only needs numpy. Anything
heavier (pyrtlsdr for hardware, scipy for reference, pyqtgraph/PyQt6 for GUIs,
sounddevice for audio, torch for ML) is imported lazily inside the function that
needs it, so ``import sdrkit`` works -- and the DFT tests run -- on a bare
numpy install.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import transforms  # noqa: F401  (re-export the Stage 1 lesson module)

__all__ = ["transforms", "__version__"]
