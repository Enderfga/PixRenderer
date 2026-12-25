# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""PixRenderer: VAE-free streaming generative reference rendering."""

from .pipeline import PixRenderer
from .refiner import Refiner
from .streaming import Stream

__all__ = ["PixRenderer", "Refiner", "Stream"]
__version__ = "1.0.0"
