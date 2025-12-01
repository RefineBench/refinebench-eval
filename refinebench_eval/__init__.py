"""
RefineBench Evaluation Library

A user-friendly library for evaluating language models on the RefineBench benchmark.
Supports multiple refinement settings and provides both turn-level and lightweight experimental environments.
"""

__version__ = "0.1.0"
__author__ = "RefineBench Team"

from .core import RefineBenchEvaluator
from .config import RefineBenchConfig, ModelConfig, ExperimentalConfig
from .dataset import RefineBenchDataset
from .reporter import RefineBenchReporter

__all__ = [
    "RefineBenchEvaluator",
    "RefineBenchConfig", 
    "ModelConfig",
    "ExperimentalConfig",
    "RefineBenchDataset",
    "RefineBenchReporter",
]
