"""unidock-gnina-fast: High-throughput Uni-Dock GPU docking + fast exact GNINA v1.3 3D-CNN rescoring."""

__version__ = "0.1.0"

from .cnn_scorer import FastGninaCNNScorer
from .models import DEFAULT_MODELS, ensure_gnina_models
from .pipeline import dock_and_score

__all__ = [
    "__version__",
    "DEFAULT_MODELS",
    "FastGninaCNNScorer",
    "dock_and_score",
    "ensure_gnina_models",
]
