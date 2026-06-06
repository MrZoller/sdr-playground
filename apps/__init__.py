"""sdr-playground apps: GUI/hardware deliverables built on top of sdrkit.

Unlike ``sdrkit`` (numpy-only, import-clean), modules here pull in heavier deps
-- pyqtgraph/PyQt6 for the waterfall, sounddevice for audio -- but they import
those lazily inside their entry points so ``import apps.waterfall`` stays cheap.
Packaging this directory means the installed wheel exposes the apps (e.g. the
``sdr-waterfall`` console script), not just the source checkout.
"""
