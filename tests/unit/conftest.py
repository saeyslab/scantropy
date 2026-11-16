"""Shared setup for the unit tests. pytest loads this file before any test file."""

import matplotlib

matplotlib.use("Agg")  # draw figures in memory, never open a window
