"""
HFDiff — Compare Any Two Hugging Face Models Side-by-Side
==========================================================

Instantly compare architecture, size, tokenizer, and benchmarks
of any two models on the Hugging Face Hub. Works in Colab, terminal,
and as a Python library.

Usage:
    >>> from hfdiff import compare
    >>> compare("bert-base-uncased", "distilbert-base-uncased")

CLI:
    $ hfdiff bert-base-uncased distilbert-base-uncased
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__license__ = "MIT"

from hfdiff.core import compare, compare_models, ModelInfo
from hfdiff.display import print_comparison

__all__ = ["compare", "compare_models", "ModelInfo", "print_comparison"]
