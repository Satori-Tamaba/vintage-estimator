from .categories import CATEGORY_NAMES, canonical_category
from .classifier import classify
from .style import (
    StyleCandidate,
    StylePrediction,
    clear_style_reference,
    load_style_reference,
    load_style_reference_files,
    predict_style,
)
from .styles import (
    GROUP_NAMES,
    STYLE_GROUPS,
    STYLE_NAMES,
    canonical_style,
    canonical_style_group,
    group_for_style,
)

__all__ = [
    "CATEGORY_NAMES",
    "GROUP_NAMES",
    "STYLE_GROUPS",
    "STYLE_NAMES",
    "StyleCandidate",
    "StylePrediction",
    "canonical_category",
    "canonical_style",
    "canonical_style_group",
    "classify",
    "clear_style_reference",
    "group_for_style",
    "load_style_reference",
    "load_style_reference_files",
    "predict_style",
]
