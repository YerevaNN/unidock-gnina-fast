"""unidock-gnina-fast: High-throughput GPU docking (FastVinaCUDA / Uni-Dock) + exact GNINA v1.3.3 3D-CNN rescoring."""

__version__ = "0.2.0"

from .cnn_scorer import FastGninaCNNScorer
from .fast_vina_engine import CompiledPool24CNNScorer, dock_and_score_fastvina
from .models import DEFAULT_MODELS, ensure_gnina_models
from .pipeline import MODE_PRESETS, dock_and_score

__all__ = [
    "__version__",
    "DEFAULT_MODELS",
    "MODE_PRESETS",
    "FastGninaCNNScorer",
    "CompiledPool24CNNScorer",
    "dock_and_score",
    "dock_and_score_fastvina",
    "ensure_gnina_models",
]
