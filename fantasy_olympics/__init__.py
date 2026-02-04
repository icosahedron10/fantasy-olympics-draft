"""
Winter Olympics Fantasy Draft Optimization System

This package provides tools for predicting Winter Olympics medal counts
and optimizing fantasy draft selections with budget constraints.
"""

__version__ = "0.1.0"

from .predictor import OlympicsPredictor
from .optimizer import DraftOptimizer
from .backtester import Backtester

__all__ = ["OlympicsPredictor", "DraftOptimizer", "Backtester"]
