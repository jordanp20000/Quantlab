"""Pytest configuration and shared fixtures for the QuantLab test suite.

This file ensures the ``src`` directory is on ``sys.path`` so that test
modules can ``import metrics`` without requiring an installed package.
"""

import os
import sys

# Insert the src directory at the front of sys.path so that
# ``import metrics`` works regardless of the working directory.
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))
