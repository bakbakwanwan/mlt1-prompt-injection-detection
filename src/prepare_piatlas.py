"""Compatibility entry point for :mod:`src.data_preparation.prepare_piatlas`."""

from pathlib import Path
import sys

# The original audit also invokes this file directly by script path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src._compat import forward_module

forward_module(__name__, "src.data_preparation.prepare_piatlas")
