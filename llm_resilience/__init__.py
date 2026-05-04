"""
llm-resilience: Stability-based evaluation metrics for LLM response resilience.

Accepts structured JSON results as input and computes Soft Response Resilience
(R_soft) along with a suite of companion diagnostics.

Typical usage
-------------
>>> import json
>>> from llm_resilience import compute_metrics, plots
>>>
>>> with open("resilience_results.json") as f:
...     results = json.load(f)
>>>
>>> metrics = compute_metrics(results)
>>> plots.summary(results, metrics)
"""

from .metrics import compute_metrics, similarity_S
from . import plots

__version__ = "0.1.0"
__author__ = "Esmaeil Rezaei"
__email__ = "ishmaelrezaei@gmail.com"

__all__ = ["compute_metrics", "similarity_S", "plots"]
